"""
Test Qdrant Retrieval
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.retrieval_engine import RetrievalEngine

def test_retrieval():
    print("Initializing Engine...")
    engine = RetrievalEngine()
    
    # Test 1: Scoped Retrieval
    print("\n--- Test 1: Scoped Retrieval (Example 1) ---")
    
    # Check intent detection
    intent = engine.detect_entity_target("Explain Example 1")
    print(f"Entities: {intent}")
    if intent and intent[0] == 'example':
        print("✅ Correctly detected Example intent")
    else:
        print("❌ Failed to detect Example intent")
        
    # Check retrieval
    if intent:
        context = engine.retrieve_structured_context(intent[1])
        if 'error' not in context and context['text_content']:
             print(f"✅ Retrieved {len(context['text_content'])} text chunks for {intent[1]}")
             if context.get('assets'):
                 print(f"✅ Retrieved {len(context['assets'])} assets: {[a.get('path') for a in context['assets']]}")
             else:
                 print("⚠️ No assets retrieved for this section (might be expected)")
        else:
             print("❌ Failed to retrieve content")

    # Test 2: Semantic Search
    print("\n--- Test 2: Semantic Search (Height of tower) ---")
    intent = engine.detect_entity_target("Find the height of the tower if shadow is 20m")
    if not intent:
        print("✅ Correctly used General Search (No Intent)")
        # Perform search
        results = engine.hybrid_search("Find the height of the tower if shadow is 20m")
        print(f"✅ Found {len(results)} search results")
        print(f"Top 1: {results[0]['content'][:100]}...")
    else:
        print(f"❌ Incorrectly detected intent: {intent}")
    
    # Test 3: Graph Compatibility
    print("\n--- Test 3: Graph Compatibility ---")
    if hasattr(engine, 'graph') and engine.graph:
        print(f"✅ Graph loaded with {engine.graph.number_of_nodes()} nodes")
    else:
        print("⚠️ Graph not loaded (Visualization might be disabled)")

    # Test 4: Specific Question (q11 from 9.1)
    print("\n--- Test 4: Specific Question (q11 from 9.1) ---")
    intent = engine.detect_entity_target("q11 from 9.1")
    print(f"Entities: {intent}")
    
    if intent and intent[2] == '11':
        print("✅ Correctly detected Question 11")
        context = engine.retrieve_structured_context(intent[1], intent[2])
        if context.get('assets'):
            print(f"✅ Retrieved {len(context['assets'])} specific assets: {[a.get('figure_number') for a in context['assets']]}")
        else:
            print("⚠️ No specific assets found (might be correct if Q11 has no image)")
    else:
        print(f"❌ Failed to detect specific question: {intent}")


if __name__ == "__main__":
    test_retrieval()
