"""
SQLAlchemy ORM models for Math-RAG system.
Defines the relational schema for PostgreSQL storage.
"""
from datetime import datetime
from typing import List, Optional
from sqlalchemy import (
    Column, Integer, String, Text, Float, DateTime, ForeignKey,
    JSON, Boolean, Index, UniqueConstraint
)
from sqlalchemy.orm import DeclarativeBase, relationship, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base class for all models"""
    pass


class Chapter(Base):
    """Book chapter - top-level container"""
    __tablename__ = "chapters"
    
    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(500), nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    source_file: Mapped[str] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    # Relationships
    topics: Mapped[List["Topic"]] = relationship("Topic", back_populates="chapter", cascade="all, delete-orphan")
    exercises: Mapped[List["Exercise"]] = relationship("Exercise", back_populates="chapter", cascade="all, delete-orphan")
    summary: Mapped[Optional["Summary"]] = relationship("Summary", back_populates="chapter", uselist=False, cascade="all, delete-orphan")


class Topic(Base):
    """Topic/section within a chapter"""
    __tablename__ = "topics"
    
    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    chapter_id: Mapped[str] = mapped_column(String(50), ForeignKey("chapters.id"), nullable=False)
    number: Mapped[str] = mapped_column(String(20), nullable=False)
    name: Mapped[str] = mapped_column(String(500), nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    
    # Relationships
    chapter: Mapped["Chapter"] = relationship("Chapter", back_populates="topics")
    examples: Mapped[List["Example"]] = relationship("Example", back_populates="topic", cascade="all, delete-orphan")
    content_chunks: Mapped[List["ContentChunk"]] = relationship(
        "ContentChunk", 
        primaryjoin="and_(Topic.id==ContentChunk.parent_id, ContentChunk.parent_type=='topic')",
        foreign_keys="ContentChunk.parent_id",
        cascade="all, delete-orphan",
        overlaps="content_chunks"
    )
    
    __table_args__ = (
        Index("ix_topics_chapter_id", "chapter_id"),
    )


class Example(Base):
    """Worked example within a topic"""
    __tablename__ = "examples"
    
    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    topic_id: Mapped[str] = mapped_column(String(50), ForeignKey("topics.id"), nullable=False)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    
    # Relationships
    topic: Mapped["Topic"] = relationship("Topic", back_populates="examples")
    content_chunks: Mapped[List["ContentChunk"]] = relationship(
        "ContentChunk",
        primaryjoin="and_(Example.id==ContentChunk.parent_id, ContentChunk.parent_type=='example')",
        foreign_keys="ContentChunk.parent_id",
        cascade="all, delete-orphan",
        overlaps="content_chunks"
    )
    
    __table_args__ = (
        Index("ix_examples_topic_id", "topic_id"),
        Index("ix_examples_number", "number"),
    )


class Exercise(Base):
    """Exercise set within a chapter"""
    __tablename__ = "exercises"
    
    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    chapter_id: Mapped[str] = mapped_column(String(50), ForeignKey("chapters.id"), nullable=False)
    number: Mapped[str] = mapped_column(String(20), nullable=False)
    page_start: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[int] = mapped_column(Integer, nullable=False)
    
    # Relationships
    chapter: Mapped["Chapter"] = relationship("Chapter", back_populates="exercises")
    questions: Mapped[List["Question"]] = relationship("Question", back_populates="exercise", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("ix_exercises_chapter_id", "chapter_id"),
    )


class Question(Base):
    """Individual question within an exercise"""
    __tablename__ = "questions"
    
    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    exercise_id: Mapped[str] = mapped_column(String(50), ForeignKey("exercises.id"), nullable=False)
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    page_end: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    figure_ref: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    qdrant_point_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    
    # Relationships
    exercise: Mapped["Exercise"] = relationship("Exercise", back_populates="questions")
    
    __table_args__ = (
        Index("ix_questions_exercise_id", "exercise_id"),
    )


class Summary(Base):
    """Chapter summary section"""
    __tablename__ = "summaries"
    
    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    chapter_id: Mapped[str] = mapped_column(String(50), ForeignKey("chapters.id"), nullable=False, unique=True)
    number: Mapped[str] = mapped_column(String(20), nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    points: Mapped[dict] = mapped_column(JSON, default=list)  # List of summary points
    
    # Relationships
    chapter: Mapped["Chapter"] = relationship("Chapter", back_populates="summary")


class ContentChunk(Base):
    """Text content chunk - the atomic unit for embedding"""
    __tablename__ = "content_chunks"
    
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parent_type: Mapped[str] = mapped_column(String(20), nullable=False)  # topic, example
    parent_id: Mapped[str] = mapped_column(String(50), nullable=False)
    content_type: Mapped[str] = mapped_column(String(20), nullable=False)  # text, formula, image
    category: Mapped[str] = mapped_column(String(20), nullable=False)  # content, question, summary
    text: Mapped[str] = mapped_column(Text, nullable=False)
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    asset_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    qdrant_point_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    
    __table_args__ = (
        Index("ix_content_chunks_parent", "parent_type", "parent_id"),
        Index("ix_content_chunks_qdrant", "qdrant_point_id"),
    )


class Asset(Base):
    """Visual asset (image, figure, formula)"""
    __tablename__ = "assets"
    
    id: Mapped[str] = mapped_column(String(100), primary_key=True)
    asset_type: Mapped[str] = mapped_column(String(20), nullable=False)  # image, formula, table
    path: Mapped[str] = mapped_column(String(500), nullable=False)
    caption: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    vlm_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    figure_number: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    page: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    parent_type: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)  # topic, example, exercise
    parent_id: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    qdrant_point_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    
    __table_args__ = (
        Index("ix_assets_parent", "parent_type", "parent_id"),
        Index("ix_assets_figure_number", "figure_number"),
    )
