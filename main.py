"""
Main entry point for processing PDFs into hierarchical structure.
"""
import argparse
import os
import sys

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.parser import HierarchicalParser
from src.graph_builder import GraphBuilder


def main():
    parser = argparse.ArgumentParser(description="Process PDF into hierarchical structure")
    parser.add_argument("pdf_path", help="Path to the PDF file")
    parser.add_argument("--output", "-o", default=None, help="Output JSON path")
    parser.add_argument("--assets-dir", "-a", default="assets", help="Directory for extracted assets")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.pdf_path):
        print(f"Error: PDF file not found: {args.pdf_path}")
        sys.exit(1)
    
    # Set output path
    pdf_name = os.path.splitext(os.path.basename(args.pdf_path))[0]
    output_path = args.output or f"{pdf_name}_hierarchical.json"
    graph_path = f"{pdf_name}_graph.json"
    
    print("=" * 60)
    print("Hierarchical Math-RAG PDF Processor")
    print("=" * 60)
    
    # Step 1: Parse PDF
    print("\n[Step 1/3] Parsing PDF and extracting content...")
    parser_instance = HierarchicalParser(output_dir=args.assets_dir)
    document = parser_instance.process_pdf(args.pdf_path)
    
    # Step 2: Save hierarchical JSON
    print(f"\n[Step 2/3] Saving hierarchical structure to {output_path}...")
    parser_instance.save_to_json(document, output_path)
    
    # Step 3: Build and save graph
    print(f"\n[Step 3/3] Building knowledge graph...")
    graph_builder = GraphBuilder()
    graph = graph_builder.build_from_hierarchical_json(output_path)
    graph_builder.save_graph(graph_path)
    
    print("\n" + "=" * 60)
    print("Processing complete!")
    print(f"  Hierarchical JSON: {output_path}")
    print(f"  Knowledge Graph:   {graph_path}")
    print(f"  Assets Directory:  {args.assets_dir}/")
    print("=" * 60)
    
    # Print summary
    print("\nDocument Summary:")
    for chapter in document.chapters:
        print(f"  Chapter {chapter.number}: {chapter.name}")
        print(f"    Topics: {len(chapter.topics)}")
        total_examples = sum(len(t.examples) for t in chapter.topics)
        print(f"    Examples: {total_examples}")
        print(f"    Exercises: {len(chapter.exercises)}")
    print(f"  Total Assets: {len(document.all_assets)}")


if __name__ == "__main__":
    main()
