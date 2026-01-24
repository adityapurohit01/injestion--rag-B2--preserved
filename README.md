# Hierarchical Math-RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for math textbooks using **PostgreSQL + Qdrant** hybrid architecture.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     Streamlit Frontend                           │
│                        (app.py)                                  │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                  Hybrid Retrieval Engine                         │
│               (src/retrieval_engine.py)                          │
│                                                                  │
│    Entity Detection → Scoped Retrieval → Vector Search          │
└─────────────────────────────────────────────────────────────────┘
                    │                    │
                    ▼                    ▼
┌──────────────────────────┐  ┌──────────────────────────────────┐
│      PostgreSQL          │  │           Qdrant                 │
│                          │  │                                  │
│  • Chapters              │  │  • Vector embeddings             │
│  • Topics                │  │  • Semantic similarity search    │
│  • Examples              │  │  • Payload filtering             │
│  • Exercises/Questions   │  │                                  │
│  • Assets metadata       │  │                                  │
│  • Content chunks        │  │                                  │
└──────────────────────────┘  └──────────────────────────────────┘
```

## Features

- **Hierarchical Parsing**: Extracts Chapter → Topic → Example/Exercise → Content structure
- **VLM Image Analysis**: Uses Qwen VL to generate detailed image descriptions
- **Scoped Retrieval**: "Box method" returns ONLY content belonging to requested entity
- **Hybrid Search**: Combines semantic vectors (Qdrant) with relational queries (PostgreSQL)
- **Production Ready**: Proper database connections, error handling, and scalability

## Prerequisites

1. **PostgreSQL Database**
   ```bash
   # Local installation (Ubuntu/Debian)
   sudo apt install postgresql postgresql-contrib
   
   # Create database
   sudo -u postgres createdb math_rag
   ```

2. **Qdrant Vector Database**
   ```bash
   # Using Docker (recommended)
   docker run -p 6333:6333 -v $(pwd)/qdrant_storage:/qdrant/storage qdrant/qdrant
   ```

3. **OpenRouter API Key** for embeddings and LLM

## Installation

```bash
# Clone repository
git clone https://github.com/your-repo/math-rag.git
cd math-rag

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your credentials
```

## Configuration

Edit `.env` file:

```bash
# Required
OPENROUTER_API_KEY=your_openrouter_api_key

# PostgreSQL (adjust for your setup)
DATABASE_URL=postgresql://postgres:password@localhost:5432/math_rag

# Qdrant (local Docker or Qdrant Cloud)
QDRANT_URL=http://localhost:6333
QDRANT_API_KEY=  # Only for Qdrant Cloud
```

## Usage

### 1. Process PDF

```bash
python main.py MATH_PDF.pdf
```

This will:
- Extract figures (13 images)
- Parse hierarchical structure
- Generate VLM descriptions for images
- Generate text embeddings
- Save to `MATH_PDF_hierarchical.json`

### 2. Ingest to Databases

```bash
python -m src.ingestion
```

This will:
- Create PostgreSQL tables
- Insert relational data (chapters, topics, etc.)
- Upload vectors to Qdrant

### 3. Run Web Interface

```bash
streamlit run app.py
```

## Database Schema

### PostgreSQL Tables

| Table | Purpose |
|-------|---------|
| `chapters` | Book chapters with page ranges |
| `topics` | Sections within chapters |
| `examples` | Worked examples with content |
| `exercises` | Exercise sets |
| `questions` | Individual exercise questions |
| `summaries` | Chapter summaries |
| `content_chunks` | Text chunks with Qdrant point IDs |
| `assets` | Images/figures with VLM descriptions |

### Qdrant Collection

- **Name**: `math_rag_vectors`
- **Vector Size**: 3072 (text-embedding-3-large)
- **Indexed Fields**: `parent_type`, `parent_id`, `content_type`

## Project Structure

```
B2/
├── app.py                 # Streamlit web interface
├── main.py                # CLI entry point
├── requirements.txt       # Python dependencies
├── .env.example           # Environment template
├── assets/                # Extracted images
├── src/
│   ├── database.py        # DB connection management
│   ├── models.py          # SQLAlchemy ORM models
│   ├── parser.py          # PDF parser
│   ├── ingestion.py       # Hybrid ingestion
│   ├── retrieval_engine.py # Hybrid RAG engine
│   ├── embedding_client.py # OpenRouter embeddings
│   ├── vlm_client.py      # Vision-Language Model
│   ├── graph_builder.py   # (Legacy) NetworkX graph
│   └── structure_types.py # Data classes
└── MATH_PDF_hierarchical.json  # Parsed document
```

## Query Examples

```
"Explain Example 1"           → Scoped retrieval of Example 1 content + figures
"Show Exercise 9.1 questions" → List all questions from Exercise 9.1
"What is angle of elevation?" → Semantic search + parent expansion
"Question 11 from Exercise 9.1" → Specific question with its figure
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | Streamlit |
| Relational DB | PostgreSQL |
| Vector DB | Qdrant |
| Embeddings | OpenAI text-embedding-3-large |
| VLM | Qwen2.5-VL-72B |
| LLM | DeepSeek V3.2 |
| PDF Parsing | Docling + PyMuPDF |

## License

MIT License
