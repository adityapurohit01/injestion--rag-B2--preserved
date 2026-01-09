"""
Data types for hierarchical content structure.
Defines the strict hierarchy: Chapter -> Topic -> Example/Exercise -> Content
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from enum import Enum


class ContentType(Enum):
    TEXT = "text"
    IMAGE = "image"
    FORMULA = "formula"
    TABLE = "table"


class ChunkCategory(Enum):
    """Category of chunk based on its role in the document"""
    CONTENT = "content"      # Topic/Example explanatory content
    QUESTION = "question"    # Exercise question
    SUMMARY = "summary"      # Summary point


class NodeType(Enum):
    CHAPTER = "chapter"
    TOPIC = "topic"
    EXAMPLE = "example"
    EXERCISE = "exercise"
    QUESTION = "question"
    SUMMARY = "summary"
    CONTENT = "content"


@dataclass
class Asset:
    """Represents a visual asset (image, formula, table)"""
    asset_id: str
    asset_type: str  # "image", "formula", "table"
    path: str
    caption: str = ""
    bbox: Optional[Dict[str, float]] = None
    page: int = 0  # PDF page index (0-based internally, 1-based in output)
    printed_page: Optional[int] = None  # Page number printed ON the page itself
    figure_number: Optional[str] = None  # e.g., "9.4", "9.5" extracted from near the figure
    vlm_description: str = ""


@dataclass
class ContentItem:
    """Atomic content unit - text, formula, or asset reference"""
    content_type: ContentType           # TEXT, IMAGE, FORMULA, TABLE
    chunk_category: ChunkCategory       # CONTENT, QUESTION, SUMMARY
    content: str  # Text content or asset_id reference
    sequence: int  # Order within parent
    page: int
    bbox: Optional[Dict[str, float]] = None
    asset: Optional[Asset] = None  # Populated if this is an asset
    embedding: Optional[List[float]] = None  # Vector embedding for search


@dataclass
class Example:
    """A solved example with strictly scoped assets"""
    id: str
    number: int
    title: str
    page_start: int
    page_end: int
    parent_topic_id: str
    content: List[ContentItem] = field(default_factory=list)
    
    def get_assets(self) -> List[Asset]:
        """Returns ONLY assets belonging to this example"""
        return [item.asset for item in self.content if item.asset is not None]


@dataclass
class Question:
    """An exercise question"""
    id: str
    number: int
    text: str
    page: int
    figure_ref: Optional[str] = None
    page_end: Optional[int] = None  # End page for multi-line questions


@dataclass
class Exercise:
    """Exercise block containing questions"""
    id: str
    number: str  # e.g., "9.1"
    page_start: int
    page_end: int
    parent_chapter_id: str
    questions: List[Question] = field(default_factory=list)


@dataclass
class Topic:
    """A topic/section within a chapter"""
    id: str
    number: str  # e.g., "9.1"
    name: str
    page_start: int
    page_end: int
    parent_chapter_id: str
    content: List[ContentItem] = field(default_factory=list)
    examples: List[Example] = field(default_factory=list)


@dataclass
class Summary:
    """Chapter summary section"""
    id: str
    number: str  # e.g., "9.2"
    page: int
    parent_chapter_id: str
    points: List[str] = field(default_factory=list)


@dataclass
class Chapter:
    """Root container - a chapter in the textbook"""
    id: str
    number: int
    name: str
    page_start: int
    page_end: int
    topics: List[Topic] = field(default_factory=list)
    exercises: List[Exercise] = field(default_factory=list)
    summary: Optional[Summary] = None
    
    def get_all_content(self) -> List[ContentItem]:
        """Flatten all content for embedding generation"""
        all_content = []
        for topic in self.topics:
            all_content.extend(topic.content)
            for example in topic.examples:
                all_content.extend(example.content)
        return all_content


@dataclass
class HierarchicalDocument:
    """Complete structured document"""
    source_file: str
    chapters: List[Chapter] = field(default_factory=list)
    all_assets: Dict[str, Asset] = field(default_factory=dict)  # asset_id -> Asset
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to serializable dictionary"""
        import dataclasses
        return dataclasses.asdict(self)
