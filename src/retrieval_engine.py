"""
Retrieval Engine with Strict Scoping
Implements the "Box" method for scoped content retrieval.
"""
import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from rank_bm25 import BM25Okapi
import networkx as nx

from .graph_builder import GraphBuilder
from .vlm_client import VLMClient
from .embedding_client import EmbeddingClient


class RetrievalEngine:
    """
    RAG engine that respects hierarchical boundaries.
    When asked about "Example 1", retrieves ONLY Example 1's content.
    """
    
    def __init__(self, data_path: str, graph_path: str):
        self.vlm_client = VLMClient()
        self.embedding_client = EmbeddingClient()
        
        # Load hierarchical data
        with open(data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # Load graph
        self.graph_builder = GraphBuilder()
        self.graph = self.graph_builder.load_graph(graph_path)
        
        # Build search indices
        self._build_indices()
        
        # Entity patterns for intent detection
        self.entity_patterns = {
            'example': r'(?:example|ex)\.?\s*(\d+)',  # Matches 'example 1', 'ex 1'
            'exercise': r'(?:exercise|excercise|ex)\s*(\d+\.?\d*)', # Matches 'exercise 9.1', 'excercise 9.1'
            'question': r'(?:question|q)\.?\s*(\d+)', # Matches 'question 1', 'q1', 'q 1'
            'topic': r'(\d+\.\d+)\s', # Matches '9.1 '
            'figure': r'(?:fig|figure)\.?\s*([\d.]+)',  # Matches 'fig 9.4', 'figure 9.4'
        }
    
    def _build_indices(self):
        """Build BM25 and vector indices for search"""
        self.chunks = []
        self.chunk_texts = []
        self.chunk_embeddings = []
        
        # Flatten content for search
        for chapter in self.data.get('chapters', []):
            for topic in chapter.get('topics', []):
                for content in topic.get('content', []):
                    self._add_to_index(content, topic['id'])
                
                for example in topic.get('examples', []):
                    for content in example.get('content', []):
                        self._add_to_index(content, example['id'])
                        
            # Add exercises to index (crucial for general search!)
            for exercise in chapter.get('exercises', []):
                for question in exercise.get('questions', []):
                    # Questions behave like content chunks
                    q_content = {
                        'id': question['id'],
                        'content': f"Question {question['number']}: {question['text']}",
                        'type': 'text',                    # Question text is text type
                        'category': 'question',            # Mark as question category
                        'embedding': question.get('embedding'),
                        'asset_id': question.get('figure_ref')
                    }
                    self._add_to_index(q_content, exercise['id'])
                    
        
        # Build BM25 index
        tokenized = [text.lower().split() for text in self.chunk_texts]
        self.bm25 = BM25Okapi(tokenized)
        
        # Build vector matrix
        embeddings = [c.get('embedding') for c in self.chunks]
        # Handle missing embeddings (e.g. if questions lack them)
        valid_embeddings = []
        for emb in embeddings:
             if emb and len(emb) == 3072:
                 valid_embeddings.append(emb)
             else:
                 valid_embeddings.append([0.0] * self.embedding_client.dimensions)
                 
        self.embedding_matrix = np.array(valid_embeddings)
    
    def _add_to_index(self, content: Dict, parent_id: str):
        """Add content to search index with chunk metadata"""
        chunk = {
            **content,
            'parent_id': parent_id,
            'chunk_type': content.get('type', 'text'),        # text, image, formula, table
            'chunk_category': content.get('category', 'content')  # content, question, summary
        }
        self.chunks.append(chunk)
        self.chunk_texts.append(content.get('content', ''))
        self.chunk_embeddings.append(content.get('embedding', [0] * self.embedding_client.dimensions))
    
    def detect_entity_target(self, query: str) -> Optional[Tuple[str, str]]:
        """
        Detect if query targets a specific entity.
        Returns (entity_type, entity_id) or None for general queries.
        """
        import re
        query_lower = query.lower()
        
        # Check for exercise reference first (e.g. 'exercise 9.1')
        exercise_match = re.search(self.entity_patterns['exercise'], query_lower)
        if exercise_match:
            ex_num = exercise_match.group(1)
            # Find the ID
            for chapter in self.data.get('chapters', []):
                for ex in chapter.get('exercises', []):
                    if str(ex['number']) == str(ex_num):
                         return ('exercise', ex['id']) # Target the whole exercise
        
        # Check for specific question (e.g. 'q1')
        question_match = re.search(self.entity_patterns['question'], query_lower)
        if question_match:
            q_num = int(question_match.group(1))
            
            # Contextual search: Did query mention specific exercise?
            # "q1 of exercise 9.1" -> Check exercise 9.1
            if exercise_match:
                ex_num = exercise_match.group(1)
                for chapter in self.data.get('chapters', []):
                    for ex in chapter.get('exercises', []):
                         if str(ex['number']) == str(ex_num):
                             for q in ex.get('questions', []):
                                 if q['number'] == q_num:
                                     return ('question', q['id'])
            
            # Default: Search ANY exercise (or maybe first match?)
            # "q1" might mean Example 1 or Exercise 1 Question 1?
            # Prefer Questions.
            for chapter in self.data.get('chapters', []):
                for exercise in chapter.get('exercises', []):
                    for q in exercise.get('questions', []):
                        if q['number'] == q_num:
                            return ('question', q['id'])
        
        # Check for example reference
        example_match = re.search(self.entity_patterns['example'], query_lower)
        if example_match:
            return ('example', f"example_{example_match.group(1)}")
        
        # Check for figure reference (e.g. 'fig 9.4', 'figure 9.4')
        figure_match = re.search(self.entity_patterns['figure'], query_lower)
        if figure_match:
            fig_num = figure_match.group(1).rstrip('.')
            # Find the asset with matching figure_number
            for asset_id, asset_data in self.data.get('assets', {}).items():
                if str(asset_data.get('figure_number')) == str(fig_num):
                    return ('figure', asset_id)
            
        return None
    
    def retrieve_structured_context(self, entity_id: str) -> Dict[str, Any]:
        """
        THE "BOX" METHOD
        Retrieves ONLY content belonging to a specific entity.
        No cross-contamination from other examples/questions.
        """
        if entity_id not in self.graph:
            return {"error": f"Entity {entity_id} not found"}
        
        node_data = self.graph.nodes[entity_id]
        entity_type = node_data.get('type')
        
        result = {
            "entity_id": entity_id,
            "entity_type": entity_type,
            "title": node_data.get('title') or node_data.get('name', ''),
            "text_content": [],
            "assets": [],
            "formulas": []
        }
        
        # Get scoped content from graph
        content_items = self.graph_builder.get_scoped_content(entity_id)
        
        for item in content_items:
            if item['type'] in ['content', 'question']:
                result['text_content'].append({
                    'text': item['content'],
                    'sequence': item['sequence']
                })
            elif item['type'] == 'asset':
                result['assets'].append({
                    'id': item['id'],
                    'path': item['path'],
                    'caption': item['caption']
                })
        
        # Get ONLY owned assets
        owned_assets = self.graph_builder.get_example_assets(entity_id)
        existing_asset_ids = {a['id'] for a in result['assets']}
        for asset in owned_assets:
            if asset['id'] not in existing_asset_ids:
                result['assets'].append(asset)
        
        # Sort by sequence
        result['text_content'].sort(key=lambda x: x['sequence'])
        
        return result
    
    def hybrid_search(self, query: str, top_k: int = 5, alpha: float = 0.5) -> List[Dict]:
        """Hybrid search combining BM25 and vector similarity"""
        # BM25 scores
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        # Vector similarity
        query_embedding = self.embedding_client.get_embedding(query)
        query_vec = np.array(query_embedding)
        
        if self.embedding_matrix.shape[0] > 0:
            norms = np.linalg.norm(self.embedding_matrix, axis=1) * np.linalg.norm(query_vec)
            norms = np.where(norms == 0, 1, norms)
            vector_scores = np.dot(self.embedding_matrix, query_vec) / norms
        else:
            vector_scores = np.zeros(len(self.chunks))
        
        # Normalize and combine
        bm25_norm = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min() + 1e-6)
        vector_norm = (vector_scores - vector_scores.min()) / (vector_scores.max() - vector_scores.min() + 1e-6)
        
        combined = alpha * vector_norm + (1 - alpha) * bm25_norm
        
        # Get top results
        top_indices = np.argsort(combined)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append({
                **self.chunks[idx],
                'score': float(combined[idx])
            })
        
        return results
    
    def find_relevant_figures(self, query: str, top_k: int = 3, threshold: float = 0.3) -> List[Dict]:
        """
        Find figures relevant to a conceptual query using semantic search.
        
        Uses VLM descriptions of assets to find figures that match the query.
        Returns top_k figures above the similarity threshold.
        
        Args:
            query: The user's question or concept
            top_k: Maximum number of figures to return (default 3)
            threshold: Minimum similarity score (0-1) to include figure (default 0.3)
        
        Returns:
            List of relevant assets with similarity scores
        """
        assets_data = self.data.get('assets', {})
        if not assets_data:
            return []
        
        # Get query embedding
        query_embedding = self.embedding_client.get_embedding(query)
        query_vec = np.array(query_embedding)
        
        scored_assets = []
        
        for asset_id, asset in assets_data.items():
            # Combine caption and VLM description for semantic matching
            description = f"{asset.get('caption', '')} {asset.get('vlm_description', '')}".strip()
            if not description:
                continue
            
            # Get embedding for asset description
            desc_embedding = self.embedding_client.get_embedding(description)
            desc_vec = np.array(desc_embedding)
            
            # Calculate cosine similarity
            norm = np.linalg.norm(query_vec) * np.linalg.norm(desc_vec)
            if norm > 0:
                similarity = float(np.dot(query_vec, desc_vec) / norm)
            else:
                similarity = 0.0
            
            if similarity >= threshold:
                scored_assets.append({
                    'id': asset_id,
                    'path': asset.get('path'),
                    'caption': asset.get('caption', ''),
                    'vlm_description': asset.get('vlm_description', ''),
                    'figure_number': asset.get('figure_number'),
                    'score': similarity
                })
        
        # Sort by similarity score descending and return top_k
        scored_assets.sort(key=lambda x: x['score'], reverse=True)
        return scored_assets[:top_k]
    
    def is_query_related_to_book(self, query: str, threshold: float = 0.4) -> bool:
        """
        Detect if the query is related to the book's content.
        
        Checks semantic similarity between query and book topics/content.
        Returns True if query is about trigonometry, heights, distances, angles, etc.
        Returns False for out-of-book questions.
        
        Args:
            query: The user's question
            threshold: Minimum similarity to consider query related (default 0.4)
        
        Returns:
            True if query is related to book content
        """
        # Book topic keywords and descriptions
        book_topics = [
            "trigonometry heights distances angles elevation depression",
            "line of sight angle of elevation angle of depression",
            "tower building height shadow distance measurement",
            "tan sin cos trigonometric ratio",
            "figure diagram illustration example problem",
            "applications of trigonometry real world problems"
        ]
        
        # Get query embedding
        query_embedding = self.embedding_client.get_embedding(query)
        query_vec = np.array(query_embedding)
        
        # Check similarity with book topics
        for topic in book_topics:
            topic_embedding = self.embedding_client.get_embedding(topic)
            topic_vec = np.array(topic_embedding)
            
            norm = np.linalg.norm(query_vec) * np.linalg.norm(topic_vec)
            if norm > 0:
                similarity = float(np.dot(query_vec, topic_vec) / norm)
                if similarity >= threshold:
                    return True
        
        # Also check similarity with actual content from the book
        if self.chunks:
            # Sample some chunks to check
            sample_chunks = self.chunks[:min(10, len(self.chunks))]
            for chunk in sample_chunks:
                chunk_text = chunk.get('content', '')[:200]
                if chunk_text:
                    chunk_embedding = self.embedding_client.get_embedding(chunk_text)
                    chunk_vec = np.array(chunk_embedding)
                    
                    norm = np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
                    if norm > 0:
                        similarity = float(np.dot(query_vec, chunk_vec) / norm)
                        if similarity >= threshold:
                            return True
        
        return False
    
    def expand_to_parent(self, search_results: List[Dict]) -> Dict[str, Any]:
        """
        PARENT EXPANSION (Small-to-Big Retrieval)
        
        Takes search results (small chunks) and expands each to its full parent container.
        This ensures complete context: if a chunk from Example 1 is found,
        we return ALL of Example 1's content + assets.
        
        Returns:
            - text_content: Combined text from all unique parent containers
            - assets: All assets owned by those parents
            - parent_ids: List of expanded parent IDs
        """
        seen_parents = set()
        all_text = []
        all_assets = []
        parent_ids = []
        
        for result in search_results:
            parent_id = result.get('parent_id')
            
            if not parent_id or parent_id in seen_parents:
                continue
            
            seen_parents.add(parent_id)
            parent_ids.append(parent_id)
            
            # Fetch full parent context using the Box Method
            parent_context = self.retrieve_structured_context(parent_id)
            
            if 'error' not in parent_context:
                # Add all text from this parent
                for item in parent_context.get('text_content', []):
                    all_text.append({
                        'text': item['text'],
                        'sequence': item['sequence'],
                        'parent_id': parent_id,
                        'parent_title': parent_context.get('title', parent_id)
                    })
                
                # Add all assets from this parent (strictly scoped)
                for asset in parent_context.get('assets', []):
                    if asset not in all_assets:
                        all_assets.append(asset)
        
        # Sort text by parent, then by sequence within parent
        all_text.sort(key=lambda x: (x['parent_id'], x['sequence']))
        
        return {
            'text_content': all_text,
            'assets': all_assets,
            'parent_ids': parent_ids
        }
    
    def ask_tutor(self, query: str) -> Dict[str, Any]:
        """
        Main entry point for answering questions.
        Uses scoped retrieval when targeting specific entities.
        """
        # Step 1: Detect if query targets a specific entity
        entity_target = self.detect_entity_target(query)
        
        if entity_target:
            entity_type, entity_id = entity_target
            
            # Special handling for figures - return only the targeted figure
            if entity_type == 'figure':
                asset_data = self.data.get('assets', {}).get(entity_id, {})
                if asset_data:
                    # Use VLM description as context
                    context_text = f"Figure {asset_data.get('figure_number', entity_id)}:\n{asset_data.get('vlm_description', asset_data.get('caption', 'No description available'))}"
                    assets = [{
                        'id': entity_id,
                        'path': asset_data.get('path'),
                        'caption': asset_data.get('caption', ''),
                        'vlm_description': asset_data.get('vlm_description', '')
                    }]
                else:
                    context_text = f"Figure {entity_id} not found."
                    assets = []
            else:
                # Use scoped retrieval for other entity types
                context = self.retrieve_structured_context(entity_id)
                
                if 'error' in context:
                    # Fall back to general search
                    results = self.hybrid_search(query)
                    context_text = "\n\n".join([r['content'] for r in results])
                    assets = []
                else:
                    # Build context from scoped content
                    context_text = "\n\n".join([
                        item['text'] for item in context['text_content']
                    ])
                    assets = context['assets']
                    
                    # Special handling for questions: fetch referenced figure
                    if entity_type == 'question':
                        # Find the question's figure_ref from data
                        for chapter in self.data.get('chapters', []):
                            for exercise in chapter.get('exercises', []):
                                for q in exercise.get('questions', []):
                                    if q['id'] == entity_id and q.get('figure_ref'):
                                        fig_num = str(q['figure_ref']).rstrip('.')
                                        # Find matching asset
                                        for asset_id, asset_data in self.data.get('assets', {}).items():
                                            if str(asset_data.get('figure_number')) == fig_num:
                                                assets.append({
                                                    'id': asset_id,
                                                    'path': asset_data.get('path'),
                                                    'caption': asset_data.get('caption', ''),
                                                    'vlm_description': asset_data.get('vlm_description', '')
                                                })
                                                break
                                        break
        else:
            # General search with PARENT EXPANSION (Small-to-Big)
            # Step 1: Find relevant chunks (small)
            search_results = self.hybrid_search(query)
            
            # Step 2: Expand to full parent containers (big)
            expanded = self.expand_to_parent(search_results)
            
            # Build context from expanded parent content
            if expanded['text_content']:
                context_text = "\n\n".join([
                    f"[{item['parent_title']}]\n{item['text']}" 
                    for item in expanded['text_content']
                ])
            else:
                # Fallback to raw chunks if expansion fails
                context_text = "\n\n".join([r['content'] for r in search_results])
            
            # FIND RELEVANT FIGURES for conceptual queries
            # Only show figures if query is RELATED to book content
            if self.is_query_related_to_book(query, threshold=0.4):
                # In-book concept: use lower threshold to find relevant figures
                assets = self.find_relevant_figures(query, top_k=3, threshold=0.45)
            else:
                # Out-of-book question: no figures
                assets = []
        
        # Step 2: Generate answer using LLM
        system_prompt = """You are a friendly math tutor for young students.

⚠️ ABSOLUTE RULE: Write in 100% PLAIN TEXT. Never use:
- Square brackets for math: [ ] 
- Parentheses for variables: ( x )
- Backslash commands: \\frac, \\sqrt, \\text, \\Rightarrow, etc.
- Any LaTeX or mathematical markup

CORRECT examples:
- tan 60° = 87/x₁
- x₁ = 87/√3 = 29√3 m
- Distance = 58√3 ≈ 100.5 m

WRONG examples (NEVER do this):
- [ \\tan 60° = \\frac{87}{x_1} ]
- ( x_1 )
- \\Rightarrow

Format:

**Given:** list the known values

**To Find:** what we need

**Solution:**
Step 1: explanation
  calculation = result
  
Step 2: explanation
  calculation = result

**Answer:** final value with units"""
        
        prompt = f"""Context:
{context_text}

Question: {query}

Solve this step-by-step in plain text (NO LaTeX). Make it easy for a young student to understand."""
        
        answer = self.vlm_client.complete_text(prompt, system_prompt)
        
        return {
            "answer": answer,
            "query": query,
            "assets": assets,  # ONLY scoped assets
            "entity_target": entity_target
        }
    
    def get_all_examples(self) -> List[Dict]:
        """Get list of all examples for UI display"""
        examples = []
        for node_id, data in self.graph.nodes(data=True):
            if data.get('type') == 'example':
                examples.append({
                    'id': node_id,
                    'number': data.get('number'),
                    'title': data.get('title'),
                    'page': data.get('page_start')
                })
        return sorted(examples, key=lambda x: x['number'])
    
    def get_all_exercises(self) -> List[Dict]:
        """Get list of all exercises"""
        exercises = []
        for node_id, data in self.graph.nodes(data=True):
            if data.get('type') == 'exercise':
                exercises.append({
                    'id': node_id,
                    'number': data.get('number'),
                    'page': data.get('page_start')
                })
        return exercises
