"""
Hybrid Ingestion Script
Stores relational data in PostgreSQL and vectors in Qdrant.
"""
import json
import os
import sys
import uuid
from typing import List, Dict, Any, Optional

from qdrant_client.http import models

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.database import DatabaseConfig, get_qdrant, init_database
from src.models import (
    Base, Chapter, Topic, Example, Exercise, Question, 
    Summary, ContentChunk, Asset
)
from src.embedding_client import EmbeddingClient


class HybridIngester:
    """
    Ingests parsed document data into PostgreSQL + Qdrant.
    - PostgreSQL: Relational structure (chapters, topics, examples, etc.)
    - Qdrant: Vector embeddings for semantic search
    """
    
    COLLECTION_NAME = "math_rag_vectors"
    VECTOR_SIZE = 3072
    
    def __init__(self, data_path: str):
        self.data_path = data_path
        self.embedding_client = EmbeddingClient()
        self.qdrant = get_qdrant()
        
    def ingest(self):
        """Main ingestion flow"""
        print(f"Loading data from {self.data_path}...")
        with open(self.data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 1. Initialize databases
        print("Initializing PostgreSQL tables...")
        init_database()
        
        # 2. Recreate Qdrant collection
        print("Setting up Qdrant collection...")
        self._setup_qdrant_collection()
        
        # 3. Get database session
        session = DatabaseConfig.get_session()
        
        try:
            # 4. Clear existing data (for re-ingestion)
            print("Clearing existing data...")
            session.query(ContentChunk).delete()
            session.query(Asset).delete()
            session.query(Question).delete()
            session.query(Summary).delete()
            session.query(Example).delete()
            session.query(Exercise).delete()
            session.query(Topic).delete()
            session.query(Chapter).delete()
            session.commit()
            
            # 5. Process chapters
            print("Processing chapters...")
            qdrant_points = []
            
            for chapter_data in data.get('chapters', []):
                chapter = self._process_chapter(session, chapter_data, data.get('assets', {}), qdrant_points)
            
            # Flush to make examples queryable for asset linking
            session.flush()
            
            # 6. Process assets
            print("Processing assets...")
            self._process_assets(session, data.get('assets', {}), qdrant_points)
            
            # 7. Commit PostgreSQL
            session.commit()
            print(f"PostgreSQL: Committed {len(data.get('chapters', []))} chapters")
            
            # 8. Upload to Qdrant
            if qdrant_points:
                print(f"Uploading {len(qdrant_points)} vectors to Qdrant...")
                self.qdrant.upload_points(
                    collection_name=self.COLLECTION_NAME,
                    points=qdrant_points,
                    wait=True
                )
            
            print("Ingestion complete!")
            
        except Exception as e:
            session.rollback()
            raise e
        finally:
            session.close()
    
    def _setup_qdrant_collection(self):
        """Create or recreate Qdrant collection"""
        # Delete if exists
        try:
            self.qdrant.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass  # Collection doesn't exist
        
        # Create collection
        self.qdrant.create_collection(
            collection_name=self.COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=self.VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )
        
        # Create payload indexes
        self.qdrant.create_payload_index(
            collection_name=self.COLLECTION_NAME,
            field_name="parent_type",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        self.qdrant.create_payload_index(
            collection_name=self.COLLECTION_NAME,
            field_name="parent_id",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        self.qdrant.create_payload_index(
            collection_name=self.COLLECTION_NAME,
            field_name="content_type",
            field_schema=models.PayloadSchemaType.KEYWORD
        )
        print("Qdrant collection created with indexes.")
    
    def _process_chapter(self, session, chapter_data: Dict, assets: Dict, qdrant_points: List) -> Chapter:
        """Process a chapter and its children"""
        chapter = Chapter(
            id=chapter_data['id'],
            number=chapter_data['number'],
            name=chapter_data['name'],
            page_start=chapter_data['page_start'],
            page_end=chapter_data['page_end'],
            source_file=chapter_data.get('source_file')
        )
        session.add(chapter)
        
        # Process topics
        for topic_data in chapter_data.get('topics', []):
            self._process_topic(session, topic_data, chapter.id, assets, qdrant_points)
        
        # Process exercises
        for exercise_data in chapter_data.get('exercises', []):
            self._process_exercise(session, exercise_data, chapter.id, qdrant_points)
        
        # Process summary
        if chapter_data.get('summary'):
            summary_data = chapter_data['summary']
            summary = Summary(
                id=summary_data['id'],
                chapter_id=chapter.id,
                number=summary_data['number'],
                page=summary_data['page'],
                points=summary_data.get('points', [])
            )
            session.add(summary)
        
        return chapter
    
    def _process_topic(self, session, topic_data: Dict, chapter_id: str, assets: Dict, qdrant_points: List):
        """Process a topic and its content/examples"""
        topic = Topic(
            id=topic_data['id'],
            chapter_id=chapter_id,
            number=topic_data['number'],
            name=topic_data['name'],
            page_start=topic_data['page_start'],
            page_end=topic_data['page_end']
        )
        session.add(topic)
        
        # Process topic content
        for content_data in topic_data.get('content', []):
            self._process_content_chunk(session, content_data, 'topic', topic.id, qdrant_points)
        
        # Process examples
        for example_data in topic_data.get('examples', []):
            self._process_example(session, example_data, topic.id, assets, qdrant_points)
    
    def _process_example(self, session, example_data: Dict, topic_id: str, assets: Dict, qdrant_points: List):
        """Process an example and its content"""
        example = Example(
            id=example_data['id'],
            topic_id=topic_id,
            number=example_data['number'],
            title=example_data['title'],
            page_start=example_data['page_start'],
            page_end=example_data['page_end']
        )
        session.add(example)
        
        # Process example content
        for content_data in example_data.get('content', []):
            self._process_content_chunk(session, content_data, 'example', example.id, qdrant_points)
    
    def _process_exercise(self, session, exercise_data: Dict, chapter_id: str, qdrant_points: List):
        """Process an exercise and its questions"""
        exercise = Exercise(
            id=exercise_data['id'],
            chapter_id=chapter_id,
            number=exercise_data['number'],
            page_start=exercise_data['page_start'],
            page_end=exercise_data['page_end']
        )
        session.add(exercise)
        
        # Process questions
        for question_data in exercise_data.get('questions', []):
            point_id = str(uuid.uuid4())
            
            question = Question(
                id=question_data['id'],
                exercise_id=exercise.id,
                number=question_data['number'],
                text=question_data['text'],
                page=question_data['page'],
                page_end=question_data.get('page_end'),
                figure_ref=question_data.get('figure_ref'),
                qdrant_point_id=point_id
            )
            session.add(question)
            
            # Create Qdrant point for question
            text = f"Question {question.number}: {question.text}"
            embedding = self._get_or_generate_embedding(question_data, text)
            
            qdrant_points.append(models.PointStruct(
                id=point_id,
                vector=embedding,
                payload={
                    "text": text,
                    "parent_type": "exercise",
                    "parent_id": exercise.id,
                    "content_type": "question",
                    "question_number": question.number,
                    "figure_ref": question.figure_ref
                }
            ))
    
    def _process_content_chunk(self, session, content_data: Dict, parent_type: str, parent_id: str, qdrant_points: List):
        """Process a content chunk and create Qdrant point"""
        text = content_data.get('content', '')
        if not text:
            return
        
        point_id = str(uuid.uuid4())
        
        chunk = ContentChunk(
            parent_type=parent_type,
            parent_id=parent_id,
            content_type=content_data.get('type', 'text'),
            category=content_data.get('category', 'content'),
            text=text,
            sequence=content_data.get('sequence', 0),
            page=content_data.get('page', 0),
            asset_id=content_data.get('asset_id'),
            qdrant_point_id=point_id
        )
        session.add(chunk)
        
        # Create Qdrant point
        embedding = self._get_or_generate_embedding(content_data, text)
        
        qdrant_points.append(models.PointStruct(
            id=point_id,
            vector=embedding,
            payload={
                "text": text[:500],  # Store first 500 chars for preview
                "parent_type": parent_type,
                "parent_id": parent_id,
                "content_type": chunk.content_type,
                "category": chunk.category,
                "sequence": chunk.sequence
            }
        ))
    
    def _process_assets(self, session, assets_data: Dict, qdrant_points: List):
        """Process all assets and link to parent entities"""
        import re
        
        # Build mapping for linking
        examples = session.query(Example).all()
        example_id_map = {ex.id: ex for ex in examples}  # example_1 -> Example obj
        example_page_map = {}  # page -> [example_ids]
        
        # New: Map Figures referenced in text to Examples
        # content_figure_map[figure_number] = example_id
        content_figure_map = {}
        
        for ex in examples:
            # Get content chunks for this example
            chunks = session.query(ContentChunk).filter(
                ContentChunk.parent_type == 'example',
                ContentChunk.parent_id == ex.id
            ).all()
            full_text = " ".join([c.text for c in chunks])
            
            # Find references like "Fig. 9.4", "Figure 9.4"
            # Regex to capture "9.4" from "Fig. 9.4"
            refs = re.findall(r'(?:Fig|Figure)\.?\s*(\d+\.\d+)', full_text)
            for ref in refs:
                content_figure_map[ref] = ex.id

            for page in range(ex.page_start, ex.page_end + 1):
                if page not in example_page_map:
                    example_page_map[page] = []
                example_page_map[page].append(ex.id)
                
        # Build mapping from figure_ref -> exercise_id
        questions = session.query(Question).filter(Question.figure_ref.isnot(None)).all()
        figure_ref_map = {} # figure_ref -> exercise_id
        for q in questions:
            if q.figure_ref:
                figure_ref_map[q.figure_ref] = q.exercise_id
        
        for asset_id, asset_data in assets_data.items():
            point_id = str(uuid.uuid4())
            asset_page = asset_data.get('page', 0)
            figure_number = str(asset_data.get('figure_number', ''))
            
            parent_type = None
            parent_id = None
            
            # Strategy 0: Text Reference Matching (High Priority)
            # If the example text explicitly says "see Fig X.Y", link it.
            if figure_number in content_figure_map:
                parent_type = 'example'
                parent_id = content_figure_map[figure_number]
            
            # Pre-calc for efficiency (done once outside loop ideally, but this works)
            examples_with_text_refs = set(content_figure_map.values())
            
            # Strategy 1: Match figure number pattern to example number
            # e.g., fig_9_1 or 9.1 -> example_1
            # CRITICAL CHECK: Only do this if the example does NOT have explicit text references.
            if not parent_id:
                fig_match = re.search(r'(\d+)$', str(figure_number).replace('.', '_'))
                if fig_match:
                    example_num = fig_match.group(1)
                    potential_example_id = f"example_{example_num}"
                    
                    if potential_example_id in example_id_map and potential_example_id not in examples_with_text_refs:
                        parent_type = 'example'
                        parent_id = potential_example_id
            
            # Strategy 2: Match to Exercise Question via figure_ref
            if not parent_id and figure_number in figure_ref_map:
                parent_type = 'exercise'
                parent_id = figure_ref_map[figure_number]
            
            # Strategy 3: Fallback to page-based matching (for examples)
            # Only if the candidate example has NO explicit text references.
            if not parent_id and asset_page in example_page_map:
                candidate_example_id = example_page_map[asset_page][0]
                if candidate_example_id not in examples_with_text_refs:
                    parent_type = 'example'
                    parent_id = candidate_example_id
            
            # Strategy 4: Final fallback - Link to Exercise
            # If still unlinked, assume it belongs to the main exercise of the chapter
            if not parent_id:
                # Find matching exercise (e.g. fig 9.X -> Exercise 9.1)
                fig_prefix = figure_number.split('.')[0] # "9"
                
                # Check known exercises
                for ex_id in set(figure_ref_map.values()):
                    if str(ex_id).endswith(fig_prefix) or fig_prefix in str(ex_id):
                        parent_type = 'exercise'
                        parent_id = ex_id
                        break
                
                # If still no match but we have any exercise, pick the first one
                if not parent_id and figure_ref_map:
                    parent_type = 'exercise'
                    parent_id = list(figure_ref_map.values())[0]

            asset = Asset(
                id=asset_id,
                asset_type=asset_data.get('asset_type', 'image'),
                path=asset_data.get('path', ''),
                caption=asset_data.get('caption'),
                vlm_description=asset_data.get('vlm_description'),
                figure_number=figure_number,
                page=asset_page,
                bbox=asset_data.get('bbox'),
                parent_type=parent_type,
                parent_id=parent_id,
                qdrant_point_id=point_id
            )
            session.add(asset)
            
            # Create Qdrant point for asset (using VLM description)
            description = asset_data.get('vlm_description') or asset_data.get('caption', '')
            if description:
                embedding = self.embedding_client.get_embedding(description)
                
                qdrant_points.append(models.PointStruct(
                    id=point_id,
                    vector=embedding,
                    payload={
                        "text": description[:500],
                        "parent_type": parent_type or "asset",
                        "parent_id": parent_id or asset_id,
                        "content_type": "asset",
                        "asset_type": asset.asset_type,
                        "figure_number": asset.figure_number,
                        "path": asset.path
                    }
                ))
    
    def _get_or_generate_embedding(self, data: Dict, text: str) -> List[float]:
        """Get pre-computed embedding or generate new one"""
        embedding = data.get('embedding')
        if embedding and len(embedding) == self.VECTOR_SIZE:
            return embedding
        return self.embedding_client.get_embedding(text)


if __name__ == "__main__":
    # Check for input file
    input_file = "MATH_PDF_hierarchical.json"
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found. Run main.py first.")
        sys.exit(1)
    
    ingester = HybridIngester(input_file)
    ingester.ingest()
