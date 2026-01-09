"""
Knowledge Graph Builder
Constructs a graph with strict parent-child relationships for hierarchical content.
"""
import json
import networkx as nx
from typing import Dict, List, Any, Optional


class GraphBuilder:
    """
    Builds knowledge graph with strict hierarchy:
    - Chapter -> Topic -> Example -> Content
    - Each asset is OWNED by exactly one parent
    - Sequence edges preserve reading order
    """
    
    def __init__(self):
        self.graph = nx.DiGraph()
    
    def build_from_hierarchical_json(self, json_path: str) -> nx.DiGraph:
        """Build graph from hierarchical JSON document"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Add all nodes and edges
        for chapter in data.get('chapters', []):
            self._add_chapter(chapter, data.get('assets', {}))
        
        print(f"Graph built: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        return self.graph
    
    def _add_chapter(self, chapter: Dict, assets: Dict):
        """Add chapter node and its children"""
        chapter_id = chapter['id']
        
        self.graph.add_node(
            chapter_id,
            type="chapter",
            number=chapter['number'],
            name=chapter['name'],
            page_start=chapter['page_start'],
            page_end=chapter['page_end']
        )
        
        # Add topics
        prev_node = None
        for topic in chapter.get('topics', []):
            topic_id = self._add_topic(topic, chapter_id, assets)
            
            # Hierarchy edge
            self.graph.add_edge(chapter_id, topic_id, relation="HAS_TOPIC")
            
            # Sequence edge
            if prev_node:
                self.graph.add_edge(prev_node, topic_id, relation="NEXT")
            prev_node = topic_id
        
        # Add exercises
        for exercise in chapter.get('exercises', []):
            exercise_id = self._add_exercise(exercise, chapter_id, assets)
            self.graph.add_edge(chapter_id, exercise_id, relation="HAS_EXERCISE")
            
            if prev_node:
                self.graph.add_edge(prev_node, exercise_id, relation="NEXT")
            prev_node = exercise_id
        
        # Add summary
        if chapter.get('summary'):
            summary_id = self._add_summary(chapter['summary'], chapter_id)
            self.graph.add_edge(chapter_id, summary_id, relation="HAS_SUMMARY")
            
            if prev_node:
                self.graph.add_edge(prev_node, summary_id, relation="NEXT")
    
    def _add_topic(self, topic: Dict, chapter_id: str, assets: Dict) -> str:
        """Add topic node and its content"""
        topic_id = topic['id']
        
        self.graph.add_node(
            topic_id,
            type="topic",
            number=topic['number'],
            name=topic['name'],
            page_start=topic['page_start'],
            page_end=topic['page_end'],
            parent=chapter_id
        )
        
        # Add topic content
        prev_node = topic_id
        for content in topic.get('content', []):
            content_id = self._add_content(content, topic_id, assets)
            self.graph.add_edge(topic_id, content_id, relation="HAS_CONTENT")
            
            if prev_node != topic_id:
                self.graph.add_edge(prev_node, content_id, relation="NEXT")
            prev_node = content_id
        
        # Add examples
        for example in topic.get('examples', []):
            example_id = self._add_example(example, topic_id, assets)
            self.graph.add_edge(topic_id, example_id, relation="HAS_EXAMPLE")
            
            if prev_node != topic_id:
                self.graph.add_edge(prev_node, example_id, relation="NEXT")
            prev_node = example_id
        
        return topic_id
    
    def _add_example(self, example: Dict, topic_id: str, assets: Dict) -> str:
        """Add example node with STRICTLY SCOPED content"""
        example_id = example['id']
        
        self.graph.add_node(
            example_id,
            type="example",
            number=example['number'],
            title=example['title'],
            page_start=example['page_start'],
            page_end=example['page_end'],
            parent=topic_id
        )
        
        # Add example content with strict ownership
        prev_node = example_id
        for content in example.get('content', []):
            content_id = self._add_content(content, example_id, assets, strict_owner=example_id)
            
            # OWNS_ASSET for strict scoping (not just HAS_CONTENT)
            self.graph.add_edge(example_id, content_id, relation="OWNS_CONTENT")
            
            if prev_node != example_id:
                self.graph.add_edge(prev_node, content_id, relation="NEXT")
            prev_node = content_id
        
        return example_id
    
    def _add_exercise(self, exercise: Dict, chapter_id: str, assets: Dict) -> str:
        """Add exercise node with questions"""
        exercise_id = exercise['id']
        
        self.graph.add_node(
            exercise_id,
            type="exercise",
            number=exercise['number'],
            page_start=exercise['page_start'],
            page_end=exercise['page_end'],
            parent=chapter_id
        )
        
        # Add questions
        prev_node = exercise_id
        for question in exercise.get('questions', []):
            q_id = question['id']
            
            self.graph.add_node(
                q_id,
                type="question",
                number=question['number'],
                text=question['text'],
                page=question['page'],
                figure_ref=question.get('figure_ref'),
                parent=exercise_id
            )
            
            self.graph.add_edge(exercise_id, q_id, relation="HAS_QUESTION")
            
            # Link Asset if referenced
            if question.get('figure_ref'):
                ref = str(question['figure_ref']).rstrip('.')
                for a_id, a_data in assets.items():
                    if str(a_data.get('figure_number')) == ref:
                         # Add asset node if missing (ensure it exists in graph)
                         if not self.graph.has_node(a_id):
                             self.graph.add_node(
                                a_id,
                                type="asset",
                                asset_type=a_data['asset_type'],
                                path=a_data['path'],
                                caption=a_data.get('caption', ''),
                                vlm_description=a_data.get('vlm_description', ''),
                                page=a_data['page'],
                                bbox=a_data.get('bbox')
                            )
                         self.graph.add_edge(q_id, a_id, relation="REFERENCES")
                         break
            
            if prev_node != exercise_id:
                self.graph.add_edge(prev_node, q_id, relation="NEXT")
            prev_node = q_id
        
        return exercise_id
    
    def _add_summary(self, summary: Dict, chapter_id: str) -> str:
        """Add summary node"""
        summary_id = summary['id']
        
        self.graph.add_node(
            summary_id,
            type="summary",
            number=summary['number'],
            page=summary['page'],
            points=summary['points'],
            parent=chapter_id
        )
        
        return summary_id
    
    def _add_content(self, content: Dict, parent_id: str, assets: Dict, 
                     strict_owner: str = None) -> str:
        """Add content node and link to asset if present"""
        content_id = f"{parent_id}_content_{content['sequence']}"
        content_type = content.get('type', 'text')
        chunk_category = content.get('category', 'content')
        
        self.graph.add_node(
            content_id,
            type="content",
            chunk_type=content_type,              # text, image, formula, table
            chunk_category=chunk_category,         # content, question, summary
            content_type=content_type,             # Keep for backward compatibility
            text=content['content'][:500],  # First 500 chars for display
            full_text=content['content'],
            sequence=content['sequence'],
            page=content['page'],
            parent=parent_id,
            embedding=content.get('embedding')
        )
        
        # Add type-based relationship
        type_relation_map = {
            'text': 'HAS_TEXT',
            'image': 'HAS_IMAGE',
            'formula': 'HAS_FORMULA',
            'table': 'HAS_TABLE'
        }
        type_relation = type_relation_map.get(content_type, 'HAS_CONTENT')
        self.graph.add_edge(parent_id, content_id, relation=type_relation)
        
        # Link asset with strict ownership
        if content.get('asset_id') and content['asset_id'] in assets:
            asset_id = content['asset_id']
            asset = assets[asset_id]
            
            if not self.graph.has_node(asset_id):
                self.graph.add_node(
                    asset_id,
                    type="asset",
                    chunk_type=asset['asset_type'],  # image, formula, table
                    chunk_category="asset",           # assets are their own category
                    asset_type=asset['asset_type'],
                    path=asset['path'],
                    caption=asset.get('caption', ''),
                    vlm_description=asset.get('vlm_description', ''),
                    page=asset['page'],
                    bbox=asset.get('bbox')
                )
            
            # OWNS_ASSET creates strict binding
            owner = strict_owner or parent_id
            self.graph.add_edge(owner, asset_id, relation="OWNS_ASSET")
            self.graph.add_edge(content_id, asset_id, relation="REFERENCES")
            
            # Add type-based relationship for asset
            asset_type = asset['asset_type']
            asset_relation = type_relation_map.get(asset_type, 'HAS_ASSET')
            self.graph.add_edge(parent_id, asset_id, relation=asset_relation)
        
        return content_id
    
    def get_scoped_content(self, entity_id: str) -> List[Dict]:
        """
        Get content STRICTLY belonging to an entity.
        Returns only content with OWNS_CONTENT or OWNS_ASSET edges from entity.
        """
        if entity_id not in self.graph:
            return []
        
        result = []
        
        # Get direct children with ownership and type-based relations
        valid_relations = [
            'OWNS_CONTENT', 'OWNS_ASSET', 'HAS_CONTENT', 'HAS_QUESTION',
            'HAS_TEXT', 'HAS_IMAGE', 'HAS_FORMULA', 'HAS_TABLE'  # Type-based relations
        ]
        for _, target, data in self.graph.out_edges(entity_id, data=True):
            if data.get('relation') in valid_relations:
                node_data = self.graph.nodes[target]
                result.append({
                    'id': target,
                    'type': node_data.get('type'),
                    'content': node_data.get('full_text') or node_data.get('text'),
                    'sequence': node_data.get('sequence', 0),
                    'path': node_data.get('path'),  # For assets
                    'caption': node_data.get('caption'),
                })
        
        # Sort by sequence
        result.sort(key=lambda x: x.get('sequence', 0))
        
        # Special case: If entity is a Question (leaf node), include its own text
        node_data = self.graph.nodes[entity_id]
        if node_data.get('type') == 'question' and node_data.get('text'):
            result.insert(0, {
                'id': entity_id,
                'type': 'question',
                'content': f"Question {node_data.get('number')}: {node_data.get('text')}",
                'sequence': 0,
                'path': None,
                'caption': None
            })
            
        return result
    
    def get_example_assets(self, example_id: str) -> List[Dict]:
        """Get ONLY assets owned by a specific example - NO LEAKAGE"""
        assets = []
        
        for _, target, data in self.graph.out_edges(example_id, data=True):
            if data.get('relation') == 'OWNS_ASSET':
                node_data = self.graph.nodes[target]
                if node_data.get('type') == 'asset':
                    assets.append({
                        'id': target,
                        'path': node_data.get('path'),
                        'caption': node_data.get('caption'),
                        'vlm_description': node_data.get('vlm_description')
                    })
        
        return assets
    
    def save_graph(self, output_path: str):
        """Save graph to JSON"""
        data = nx.node_link_data(self.graph)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)
        print(f"Graph saved to {output_path}")
    
    def load_graph(self, input_path: str) -> nx.DiGraph:
        """Load graph from JSON"""
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.graph = nx.node_link_graph(data)
        return self.graph
