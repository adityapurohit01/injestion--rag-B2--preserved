"""
Streamlit web interface for Hierarchical Math-RAG.
Uses PostgreSQL + Qdrant hybrid backend.
"""
import streamlit as st
import os
import sys

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.retrieval_engine import HybridRetrievalEngine


# Page config
st.set_page_config(
    page_title="Math Tutor AI",
    page_icon="📚",
    layout="wide"
)


@st.cache_resource
def get_engine():
    """Initialize retrieval engine (cached)"""
    try:
        return HybridRetrievalEngine()
    except Exception as e:
        st.error(f"Failed to initialize engine: {e}")
        return None


def display_asset(asset: dict):
    """Display an asset (image/formula)"""
    if asset.get('path') and os.path.exists(asset['path']):
        st.image(asset['path'], caption=asset.get('caption', ''))
    elif asset.get('caption'):
        st.info(f"📷 {asset['caption']}")


def main():
    st.title("📚 Math Tutor AI")
    st.markdown("*Hierarchical RAG with PostgreSQL + Qdrant*")
    
    # Initialize engine
    engine = get_engine()
    
    if engine is None:
        st.error("⚠️ Database connection failed. Please check your configuration:")
        st.code("""
# Required in .env:
QDRANT_URL=http://localhost:6333
OPENROUTER_API_KEY=your_api_key

# Optional PostgreSQL (SQLite used if not set):
# DATABASE_URL=postgresql://user:password@localhost:5432/math_rag
        """, language="bash")
        st.info("Run the pipeline first with: `python main.py MATH_PDF.pdf && python -m src.ingestion`")
        return
    
    # Sidebar - Navigation
    with st.sidebar:
        st.header("📖 Content Browser")
        
        # List chapters
        st.subheader("Chapters")
        try:
            chapters = engine.get_all_chapters()
            for ch in chapters:
                st.write(f"**Ch {ch['number']}**: {ch['name']}")
        except Exception as e:
            st.warning(f"Could not load chapters: {e}")
        
        # List examples
        st.subheader("Examples")
        try:
            examples = engine.get_all_examples()
            for ex in examples:
                if st.button(f"Example {ex['number']}", key=f"ex_{ex['id']}"):
                    st.session_state.selected_entity = ex['id']
        except Exception as e:
            st.warning(f"Could not load examples: {e}")
        
        # List exercises
        st.subheader("Exercises")
        try:
            exercises = engine.get_all_exercises()
            for ex in exercises:
                if st.button(f"Exercise {ex['number']}", key=f"exer_{ex['id']}"):
                    st.session_state.selected_entity = ex['id']
        except Exception as e:
            st.warning(f"Could not load exercises: {e}")
    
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
                try:
                    result = engine.ask_tutor(prompt)
                except Exception as e:
                    result = {"answer": f"Error: {e}", "assets": [], "entity_target": None}
            
            st.markdown(result["answer"])
            
            # Show scoped assets
            if result.get("assets"):
                st.subheader("📷 Related Figures")
                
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
        if st.button("📝 Show Exercises"):
            st.session_state.messages.append({"role": "user", "content": "Show all exercise questions"})
            st.rerun()
    
    with col4:
        if st.button("🧹 Clear Chat"):
            st.session_state.messages = []
            st.rerun()


if __name__ == "__main__":
    main()
