# Hierarchical Math-RAG System 📚

A specialized RAG (Retrieval-Augmented Generation) system designed for math textbooks. It preserves the hierarchical structure of mathematical content (Chapters → Topics → Examples) and implements "Smart Figure Retrieval" for conceptual understanding.

## 🏗️ System Architecture

The system is built on a modular pipeline architecture:

```mermaid
graph TD
    PDF[Input PDF] --> Parser[Hierarchical Parser]
    Parser --> |Extracts| Text[Text Content]
    Parser --> |Crops| Images[Visual Assets]
    
    Text --> Structure[Hierarchical JSON]
    Images --> VLM[VLM Client]
    VLM --> |Describes| Captions[Image Descriptions]
    
    Structure --> Graph[Graph Builder]
    Captions --> Graph
    
    Graph --> KG[Knowledge Graph]
    KG --> Retrieval[Retrieval Engine]
    Retrieval --> UI[Streamlit App]
```

## 🔄 Data Flow Pipeline

### 1. **Ingestion & Parsing** (`src/parser.py`)
- **Input:** Raw PDF textbook.
- **Process:**
  - **Layout Analysis:** Uses `Docling` to identify text blocks, tables, and headers.
  - **Hierarchy Detection:** Regex-based state machine identifies structure (Chapters, Topics, Examples, Exercises).
  - **Asset Extraction:** 
    - Detects figure mentions (e.g., "Fig 9.1").
    - Uses `PyMuPDF` to render and crop the corresponding visual area.
    - Saves images to `assets/` directory.

### 2. **Enrichment** (`src/vlm_client.py`)
- **Process:**
  - Each extracted image is sent to a Vision-Language Model (VLM).
  - Generates a semantic description of the mathematical diagram (e.g., "A right-angled triangle showing angle of elevation...").
  - These descriptions are critical for semantic search.

### 3. **Graph Construction** (`src/graph_builder.py`)
- **Process:** Converts hierarchical JSON into a directed graph (NetworkX).
- **Nodes:** Chapters, Topics, Examples, Text Chunks, Images, Formulas.
- **Relationships:**
  - `HAS_TOPIC`, `OWNS_CONTENT`, `HAS_EXAMPLE` (Structural).
  - `HAS_TEXT`, `HAS_IMAGE`, `HAS_FORMULA` (Type-based).
  - `REFERENCES` (Content → Asset links).

### 4. **Retrieval Engine** (`src/retrieval_engine.py`)
- **Strict Scoping:** Queries like "Example 1" retrieve *only* content within that specific example's subgraph.
- **Concept Search:** Queries like "angle of elevation" trigger **Smart Figure Retrieval**:
  - Semantic search over VLM descriptions.
  - Returns top figures with similarity > 0.45.
  - Distinguishes between "in-book" concepts (show figures) and "out-of-book" questions (no figures).

## 🖼️ Image Extraction Pipeline Details

The image extraction is a multi-step process designed for high accuracy:

1. **Text Trigger:** Parser scans for text patterns like `Fig. 1.2`, `Figure 9.3`.
2. **Bounding Box Proposal:** 
   - Identifies the visual zone immediately *above* or *below* the caption.
   - Uses heuristics to avoid cropping text.
3. **High-Res Rendering:** 
   - Uses `PyMuPDF` (Fitz) to render the PDF page at 300 DPI.
   - Precision cropping based on calculated coordinates.
4. **VLM Description:** 
   - Validates the image content using AI.
   - Generates a textual description for the search index.

## 🚀 Usage

### Installation
```bash
pip install -r requirements.txt
```

### Configuration
1. Create `.env` file:
   ```bash
   OPENROUTER_API_KEY=your_key_here
   ```

### Running the Pipeline
process a textbook:
```bash
python main.py math_textbook.pdf
```

### interacting with the AI
Start the web interface:
```bash
streamlit run app.py
```

## 📂 Project Structure

- `src/parser.py`: Core PDF parsing logic.
- `src/retrieval_engine.py`: Hybrid search (BM25 + Vector) retrieval logic.
- `src/graph_builder.py`: Knowledge graph construction.
- `src/structure_types.py`: Data models (Pydantic/Dataclasses).
- `src/vlm_client.py`: Interface for Vision-Language Models.
- `src/embedding_client.py`: Interface for text embeddings.
- `app.py`: Streamlit frontend.
- `main.py`: CLI entry point.
