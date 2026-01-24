"""
Database configuration and connection management.
Provides SQLite/PostgreSQL (SQLAlchemy) and Qdrant client connections.
"""
import os
from typing import Optional
from dotenv import load_dotenv

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from qdrant_client import QdrantClient

load_dotenv()


class DatabaseConfig:
    """Centralized database configuration"""
    
    _engine = None
    _SessionLocal = None
    _qdrant_client = None
    
    @classmethod
    def get_database_url(cls) -> str:
        """Get database connection URL (PostgreSQL or SQLite fallback)"""
        url = os.getenv("DATABASE_URL")
        if not url:
            # Fallback to SQLite for local development
            sqlite_path = os.path.join(os.path.dirname(__file__), "..", "math_rag.db")
            url = f"sqlite:///{os.path.abspath(sqlite_path)}"
            print(f"Using SQLite database: {sqlite_path}")
        return url
    
    @classmethod
    def get_engine(cls):
        """Get or create SQLAlchemy engine"""
        if cls._engine is None:
            url = cls.get_database_url()
            # SQLite doesn't support connection pooling
            if url.startswith("sqlite"):
                cls._engine = create_engine(url, connect_args={"check_same_thread": False})
            else:
                cls._engine = create_engine(
                    url,
                    pool_size=5,
                    max_overflow=10,
                    pool_pre_ping=True
                )
        return cls._engine
    
    @classmethod
    def get_session_factory(cls):
        """Get or create session factory"""
        if cls._SessionLocal is None:
            cls._SessionLocal = sessionmaker(
                autocommit=False,
                autoflush=False,
                bind=cls.get_engine()
            )
        return cls._SessionLocal
    
    @classmethod
    def get_session(cls) -> Session:
        """Create a new database session"""
        SessionLocal = cls.get_session_factory()
        return SessionLocal()
    
    @classmethod
    def get_qdrant_client(cls) -> QdrantClient:
        """Get or create Qdrant client"""
        if cls._qdrant_client is None:
            qdrant_url = os.getenv("QDRANT_URL", "http://localhost:6333")
            qdrant_api_key = os.getenv("QDRANT_API_KEY", "").strip()
            
            if qdrant_api_key:
                # Remote Qdrant with API key
                cls._qdrant_client = QdrantClient(
                    url=qdrant_url,
                    api_key=qdrant_api_key
                )
            else:
                # Local Qdrant server (no auth)
                cls._qdrant_client = QdrantClient(url=qdrant_url)
        
        return cls._qdrant_client


# Convenience functions
def get_db() -> Session:
    """Get database session (for use in with statements)"""
    db = DatabaseConfig.get_session()
    try:
        yield db
    finally:
        db.close()


def get_qdrant() -> QdrantClient:
    """Get Qdrant client"""
    return DatabaseConfig.get_qdrant_client()


def init_database():
    """Initialize database tables"""
    from .models import Base
    engine = DatabaseConfig.get_engine()
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully.")
