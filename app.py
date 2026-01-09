"""
Streamlit web interface for Hierarchical Math-RAG.
"""
import streamlit as st
import os
import sys
import json
import networkx as nx

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.retrieval_engine import RetrievalEngine


# Page config
st.set_page_config(
    page_title="Math Tutor AI",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def get_engine():
    """Initialize retrieval engine (cached)"""
    data_path = os.getenv("DATA_PATH", "MATH_PDF_hierarchical.json")
    graph_path = os.getenv("GRAPH_PATH", "MATH_PDF_graph.json")
    
    if not os.path.exists(data_path) or not os.path.exists(graph_path):
        return None
    
    return RetrievalEngine(data_path, graph_path)


def display_asset(asset: dict):
    """Display an asset (image/formula)"""
    if asset.get('path') and os.path.exists(asset['path']):
        st.image(asset['path'], caption=asset.get('caption', ''))
    elif asset.get('caption'):
        st.info(f"📷 {asset['caption']}")


def visualize_graph(engine, entity_id: str = None):
    """Visualize knowledge graph or subgraph"""
    import matplotlib.pyplot as plt
    
    graph = engine.graph
    
    if entity_id and entity_id in graph:
        # Get subgraph around entity
        nodes = {entity_id}
        for _, target in graph.out_edges(entity_id):
            nodes.add(target)
        for source, _ in graph.in_edges(entity_id):
            nodes.add(source)
        subgraph = graph.subgraph(nodes)
    else:
        # Show overview (just top-level nodes)
        top_nodes = [n for n, d in graph.nodes(data=True) 
                     if d.get('type') in ['chapter', 'topic', 'example', 'exercise']][:20]
        subgraph = graph.subgraph(top_nodes)
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Color by type
    color_map = {
        'chapter': '#e1f5fe',
        'topic': '#fff3e0',
        'example': '#e8f5e9',
        'exercise': '#fce4ec',
        'content': '#f5f5f5',
        'asset': '#fff9c4'
    }
    
    colors = [color_map.get(graph.nodes[n].get('type', 'content'), '#ffffff') 
              for n in subgraph.nodes()]
    
    pos = nx.spring_layout(subgraph, seed=42)
    nx.draw(subgraph, pos, ax=ax, with_labels=True, node_color=colors,
            node_size=1500, font_size=8, font_weight='bold',
            edge_color='#cccccc', arrows=True)
    
    st.pyplot(fig)


def main():
    st.title("📚 Math Tutor AI")
    st.markdown("*Hierarchical RAG with Strict Asset Scoping*")
    
    # Initialize engine
    engine = get_engine()
    
    if engine is None:
        st.error("⚠️ Data files not found. Please run the pipeline first:")
        st.code("python main.py MATH_PDF.pdf", language="bash")
        return
    
    # Sidebar - Navigation
    with st.sidebar:
        st.header("📖 Content Browser")
        
        # List examples
        st.subheader("Examples")
        examples = engine.get_all_examples()
        for ex in examples:
            if st.button(f"Example {ex['number']}", key=f"ex_{ex['id']}"):
                st.session_state.selected_entity = ex['id']
        
        # List exercises
        st.subheader("Exercises")
        exercises = engine.get_all_exercises()
        for ex in exercises:
            if st.button(f"Exercise {ex['number']}", key=f"exer_{ex['id']}"):
                st.session_state.selected_entity = ex['id']
        
        st.divider()
        
        # Show graph option
        if st.checkbox("Show Knowledge Graph"):
            st.subheader("Graph View")
            visualize_graph(engine, st.session_state.get('selected_entity'))
    
    # Main area - Chat
    st.header("💬 Ask Me Anything")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Display assets if any
            if message.get("assets"):
                st.subheader("📷 Related Figures")
                cols = st.columns(min(3, len(message["assets"])))
                for i, asset in enumerate(message["assets"]):
                    with cols[i % 3]:
                        display_asset(asset)
    
    # Chat input
    if prompt := st.chat_input("Ask about trigonometry, examples, or exercises..."):
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = engine.ask_tutor(prompt)
            
            st.markdown(result["answer"])
            
            # Show scoped assets
            if result.get("assets"):
                st.subheader("📷 Figures for This Section")
                st.caption("*These assets belong ONLY to the requested content*")
                
                cols = st.columns(min(3, len(result["assets"])))
                for i, asset in enumerate(result["assets"]):
                    with cols[i % 3]:
                        display_asset(asset)
            
            # Show entity detection
            if result.get("entity_target"):
                st.caption(f"🎯 Detected target: `{result['entity_target'][1]}`")
        
        # Save to history
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "assets": result.get("assets", [])
        })
    
    # Quick actions
    st.divider()
    st.subheader("🚀 Quick Actions")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📐 Explain Example 1"):
            st.session_state.messages.append({"role": "user", "content": "Explain Example 1"})
            st.rerun()
    
    with col2:
        if st.button("📐 Explain Example 2"):
            st.session_state.messages.append({"role": "user", "content": "Explain Example 2"})
            st.rerun()
    
    with col3:
        if st.button("📝 Show Exercise 9.1"):
            st.session_state.messages.append({"role": "user", "content": "Show Exercise 9.1 questions"})
            st.rerun()
    
    with col4:
        if st.button("🧹 Clear Chat"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
