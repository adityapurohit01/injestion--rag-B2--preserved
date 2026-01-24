"""
Hybrid Retrieval Engine
Combines PostgreSQL (structure/metadata) with Qdrant (vector search).
"""
import re
from typing import List, Dict, Any, Optional, Tuple

from sqlalchemy import or_
from sqlalchemy.orm import Session
from qdrant_client.http import models

from .database import DatabaseConfig, get_qdrant
from .models import Chapter, Topic, Example, Exercise, Question, Asset, ContentChunk
from .vlm_client import VLMClient
from .embedding_client import EmbeddingClient


class HybridRetrievalEngine:
    """
    Production-ready RAG engine using PostgreSQL + Qdrant.
    - PostgreSQL: Entity lookups, hierarchical queries, metadata
    - Qdrant: Semantic vector search
    """
    
    COLLECTION_NAME = "math_rag_vectors"
    
    def __init__(self):
        self.qdrant = get_qdrant()
        self.vlm_client = VLMClient()
        self.embedding_client = EmbeddingClient()
        
        # Entity patterns for intent detection
        self.entity_patterns = {
            'example': r'(?:example|ex)\.?\s*(\d+)',
            'exercise': r'(?:exercise|excercise|ex)\s*(\d+\.?\d*)',
            'question': r'(?:question|q)\.?\s*(\d+)',
            'topic': r'(\d+\.\d+)\s',
            'figure': r'(?:fig|figure)\.?\s*([\d.]+)',
        }
    
    def _get_session(self) -> Session:
        """Get a new database session"""
        return DatabaseConfig.get_session()
    
    # ==================== Entity Detection ====================
    
    def detect_entity_target(self, query: str) -> Optional[Tuple[str, str, Optional[str]]]:
        """
        Detect if query targets a specific entity.
        Returns (entity_type, entity_id, optional_sub_id) or None.
        """
        query_lower = query.lower()
        
        # 1. Example
        match = re.search(self.entity_patterns['example'], query_lower)
        if match:
            return ('example', f"example_{match.group(1)}", None)
        
        # 2. Exercise & Question combo
        combo_match = re.search(
            r'(?:question|q)\.?\s*(\d+).*(?:from|in|of|at)\s*(?:exercise\s*)?(\d+\.\d+)',
            query_lower
        )
        if combo_match:
            q_num = combo_match.group(1)
            ex_num = combo_match.group(2)
            return ('question', f"exercise_{ex_num}", q_num)
        
        # 3. Exercise
        ex_match = re.search(self.entity_patterns['exercise'], query_lower)
        if ex_match:
            ex_id = f"exercise_{ex_match.group(1)}"
            
            # Check for specific question
            q_match = re.search(r'(?:question|q)\.?\s*(\d+)', query_lower)
            if q_match:
                return ('question', ex_id, q_match.group(1))
            
            return ('exercise', ex_id, None)
        
        # 4. Figure
        fig_match = re.search(self.entity_patterns['figure'], query_lower)
        if fig_match:
            fig_num = fig_match.group(1).rstrip('.')
            session = self._get_session()
            try:
                asset = session.query(Asset).filter(Asset.figure_number == fig_num).first()
                if asset:
                    return ('figure', asset.path, None)
            finally:
                session.close()
        
        return None
    
    # ==================== Structured Retrieval ====================
    
    def retrieve_structured_context(self, entity_id: str, sub_id: str = None) -> Dict[str, Any]:
        """
        THE "BOX" METHOD - Retrieves ONLY content belonging to a specific entity.
        Uses PostgreSQL for structure, Qdrant for any vector-based filtering if needed.
        """
        session = self._get_session()
        
        try:
            result = {
                "entity_id": entity_id,
                "text_content": [],
                "assets": [],
                "formulas": []
            }
            
            # Determine entity type from ID pattern
            if entity_id.startswith("example_"):
                example = session.query(Example).filter(Example.id == entity_id).first()
                if not example:
                    return {"error": f"Example {entity_id} not found"}
                
                # Get content chunks
                chunks = session.query(ContentChunk).filter(
                    ContentChunk.parent_type == "example",
                    ContentChunk.parent_id == entity_id
                ).order_by(ContentChunk.sequence).all()
                
                for chunk in chunks:
                    result['text_content'].append({
                        'text': chunk.text,
                        'sequence': chunk.sequence
                    })
                
                # Get all assets linked to this example via parent_id
                assets = session.query(Asset).filter(
                    Asset.parent_type == "example",
                    Asset.parent_id == entity_id
                ).all()
                
                for asset in assets:
                    result['assets'].append(self._asset_to_dict(asset))
                
            elif entity_id.startswith("exercise_"):
                exercise = session.query(Exercise).filter(Exercise.id == entity_id).first()
                if not exercise:
                    return {"error": f"Exercise {entity_id} not found"}
                
                # Get questions
                questions = session.query(Question).filter(
                    Question.exercise_id == entity_id
                ).order_by(Question.number).all()
                
                target_figure_ref = None
                
                for q in questions:
                    result['text_content'].append({
                        'text': f"Question {q.number}: {q.text}",
                        'sequence': q.number
                    })
                    
                    # Check for specific question's figure ref
                    if sub_id and str(q.number) == str(sub_id):
                        target_figure_ref = q.figure_ref
                
                # Get assets for this exercise
                if target_figure_ref:
                    # Only get the referenced figure
                    asset = session.query(Asset).filter(
                        Asset.figure_number == target_figure_ref
                    ).first()
                    if asset:
                        result['assets'].append(self._asset_to_dict(asset))
                else:
                    # Get all assets linked to this exercise's questions
                    for q in questions:
                        if q.figure_ref:
                            asset = session.query(Asset).filter(
                                Asset.figure_number == q.figure_ref
                            ).first()
                            if asset and self._asset_to_dict(asset) not in result['assets']:
                                result['assets'].append(self._asset_to_dict(asset))
            
            elif entity_id.startswith("topic_"):
                topic = session.query(Topic).filter(Topic.id == entity_id).first()
                if not topic:
                    return {"error": f"Topic {entity_id} not found"}
                
                # Get content chunks
                chunks = session.query(ContentChunk).filter(
                    ContentChunk.parent_type == "topic",
                    ContentChunk.parent_id == entity_id
                ).order_by(ContentChunk.sequence).all()
                
                for chunk in chunks:
                    result['text_content'].append({
                        'text': chunk.text,
                        'sequence': chunk.sequence
                    })
            
            return result
            
        finally:
            session.close()
    
    def _asset_to_dict(self, asset: Asset) -> Dict:
        """Convert Asset model to dict"""
        return {
            'path': asset.path,
            'caption': asset.caption,
            'vlm_description': asset.vlm_description,
            'figure_number': asset.figure_number
        }
    
    # ==================== Vector Search ====================
    
    def hybrid_search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Dense vector search using Qdrant"""
        query_embedding = self.embedding_client.get_embedding(query)
        
        search_result = self.qdrant.query_points(
            collection_name=self.COLLECTION_NAME,
            query=query_embedding,
            limit=top_k
        ).points
        
        results = []
        for hit in search_result:
            results.append({
                'content': hit.payload.get('text'),
                'type': hit.payload.get('content_type'),
                'parent_type': hit.payload.get('parent_type'),
                'parent_id': hit.payload.get('parent_id'),
                'score': hit.score,
                'payload': hit.payload
            })
        
        return results
    
    def expand_to_parent(self, search_results: List[Dict]) -> Dict[str, Any]:
        """
        PARENT EXPANSION
        Takes search results -> finds unique parents -> retrieves full context for each.
        """
        seen_parents = set()
        all_text = []
        all_assets = []
        
        for res in search_results:
            parent_id = res.get('parent_id')
            parent_type = res.get('parent_type')
            
            if not parent_id or parent_id in seen_parents:
                continue
            
            seen_parents.add(parent_id)
            
            # Construct entity_id based on parent_type
            if parent_type in ['topic', 'example', 'exercise']:
                context = self.retrieve_structured_context(parent_id)
                
                if 'error' not in context:
                    for item in context['text_content']:
                        all_text.append({
                            'text': item['text'],
                            'sequence': item['sequence'],
                            'parent_id': parent_id
                        })
                    all_assets.extend(context['assets'])
        
        # Sort items
        all_text.sort(key=lambda x: (x['parent_id'], x['sequence']))
        
        return {
            'text_content': all_text,
            'assets': all_assets
        }
    
    # ==================== UI Helpers ====================
    
    def get_all_examples(self) -> List[Dict]:
        """Get all examples from PostgreSQL"""
        session = self._get_session()
        try:
            examples = session.query(Example).order_by(Example.number).all()
            return [
                {
                    'id': e.id,
                    'number': e.number,
                    'title': e.title,
                    'page': e.page_start
                }
                for e in examples
            ]
        finally:
            session.close()
    
    def get_all_exercises(self) -> List[Dict]:
        """Get all exercises from PostgreSQL"""
        session = self._get_session()
        try:
            exercises = session.query(Exercise).order_by(Exercise.number).all()
            return [
                {
                    'id': e.id,
                    'number': e.number,
                    'page': e.page_start
                }
                for e in exercises
            ]
        finally:
            session.close()
    
    def get_all_chapters(self) -> List[Dict]:
        """Get all chapters from PostgreSQL"""
        session = self._get_session()
        try:
            chapters = session.query(Chapter).order_by(Chapter.number).all()
            return [
                {
                    'id': c.id,
                    'number': c.number,
                    'name': c.name,
                    'page_start': c.page_start,
                    'page_end': c.page_end
                }
                for c in chapters
            ]
        finally:
            session.close()
    
    # ==================== Main Entry Point ====================
    
    def retrieve_relevant_images(self, query: str, top_k: int = 3, score_threshold: float = 0.35) -> List[Dict]:
        """
        Retrieve relevant images directly using vector search.
        Returns top_k images if they meet the score_threshold.
        """
        query_embedding = self.embedding_client.get_embedding(query)
        
        # Filter for assets only
        asset_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="content_type",
                    match=models.MatchValue(value="asset")
                )
            ]
        )
        
        search_result = self.qdrant.query_points(
            collection_name=self.COLLECTION_NAME,
            query=query_embedding,
            query_filter=asset_filter,
            limit=top_k
        ).points
        
        assets = []
        for hit in search_result:
            if hit.score < score_threshold:
                continue
                
            payload = hit.payload
            assets.append({
                'path': payload.get('path'),
                'caption': payload.get('text'), # Use description as caption
                'vlm_description': payload.get('text'),
                'figure_number': payload.get('figure_number'),
                'score': hit.score
            })
            
        return assets

    def ask_tutor(self, query: str) -> Dict[str, Any]:
        """Main entry point for answering questions."""
        # Step 1: Detect Intent
        intent = self.detect_entity_target(query)
        
        assets = []
        context_text = ""
        entity_target = None
        
        if intent:
            entity_type, entity_id, sub_id = intent
            entity_target = (entity_type, entity_id)
            
            if entity_type == 'figure':
                # Direct figure lookup
                session = self._get_session()
                try:
                    asset = session.query(Asset).filter(Asset.path == entity_id).first()
                    if asset:
                        asset_dict = self._asset_to_dict(asset)
                        assets.append(asset_dict)
                        
                        # Add VLM description to context so LLM can "see" it
                        desc = asset.vlm_description or asset.caption or "No description available."
                        context_text = (
                            f"User asked about Figure: {asset.figure_number}\n"
                            f"Image Description (Visible to you): {desc}\n"
                            "Use this description to explain the figure to the user."
                        )
                    else:
                        context_text = f"Figure {entity_id} not found in database."
                finally:
                    session.close()
            else:
                # Scoped Retrieval ("box" method)
                context = self.retrieve_structured_context(entity_id, sub_id)
                if 'error' in context:
                    # Fallback to general search
                    search_results = self.hybrid_search(query)
                    context_text = "\n\n".join([r['content'] for r in search_results if r.get('content')])
                else:
                    context_text = "\n\n".join([t['text'] for t in context['text_content']])
                    assets = context['assets']
        else:
            # General Search + Expansion
            search_results = self.hybrid_search(query)
            expanded = self.expand_to_parent(search_results)
            
            if expanded['text_content']:
                context_text = "\n\n".join([t['text'] for t in expanded['text_content']])
                # Use strict assets from context first
                assets = expanded['assets']
            else:
                context_text = "No relevant context found in the book."
            
            # Additional Top-K Image Retrieval for general queries
            # Merge with existing assets, up to top_k=3 total
            # We prioritize scoped assets, then vector-retrieved assets
            
            # Deduplicate existing assets by path
            seen_paths = set(a['path'] for a in assets)
            
            # Fetch more if we have less than 3
            if len(assets) < 3:
                more_assets = self.retrieve_relevant_images(query, top_k=3)
                for ma in more_assets:
                    if ma['path'] not in seen_paths:
                        assets.append(ma)
                        seen_paths.add(ma['path'])
                        if len(assets) >= 3:
                            break
        
        # Step 2: Generate Answer
        system_prompt = (
            "You are a professional and patient math tutor explaining concepts to a school-level student. "
            "Follow these rules strictly:\n"
            "1. Explain concepts simply and clearly.\n"
            "2. Use standard LaTeX for ALL mathematical notation. "
            "Use single `$` for inline math (e.g., $x^2$) and double `$$` for block math equations.\n"
            "3. DO NOT use `(...)` or `[...]` for LaTeX containers.\n"
            "4. If the question is outside the scope of the provided context, politely mention that it's outside the textbook context."
        )
        prompt = f"Context:\n{context_text}\n\nQuestion: {query}"
        
        answer = self.vlm_client.complete_text(prompt, system_prompt)
        
        return {
            "answer": answer,
            "query": query,
            "assets": assets,
            "entity_target": entity_target
        }


# Backward compatibility alias
RetrievalEngine = HybridRetrievalEngine
