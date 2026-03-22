"""Settings page for configuration."""

import streamlit as st


def render_settings_page(rag_pipeline):
    """Render the settings page."""
    
    st.title("⚙️ Settings")
    st.markdown("Configure the Document Intelligence System.")
    
    # Model Settings
    st.subheader("🤖 Model Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.text_input(
            "Embedding Model",
            value=rag_pipeline._embedder.model_name,
            disabled=True,
            help="Embedding model (requires restart to change)"
        )
    
    with col2:
        st.text_input(
            "LLM Model",
            value=rag_pipeline._llm.model_name,
            disabled=True,
            help="Language model (requires restart to change)"
        )
    
    st.divider()
    
    # Generation Settings
    st.subheader("📝 Generation Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        new_temp = st.slider(
            "Temperature",
            min_value=0.0,
            max_value=1.0,
            value=rag_pipeline._llm.temperature,
            step=0.1,
            help="Higher = more creative, Lower = more focused"
        )
    
    with col2:
        new_max_tokens = st.slider(
            "Max New Tokens",
            min_value=64,
            max_value=1024,
            value=rag_pipeline._llm.max_new_tokens,
            step=64,
            help="Maximum length of generated response"
        )
    
    if st.button("💾 Save Generation Settings"):
        rag_pipeline._llm.update_generation_params(
            temperature=new_temp,
            max_new_tokens=new_max_tokens,
        )
        st.success("✅ Settings saved!")
    
    st.divider()
    
    # Retrieval Settings
    st.subheader("🔍 Retrieval Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.number_input(
            "Default Top-K",
            min_value=1,
            max_value=10,
            value=rag_pipeline.top_k,
            help="Default number of chunks to retrieve"
        )
    
    with col2:
        st.number_input(
            "Chunk Size",
            min_value=100,
            max_value=2000,
            value=rag_pipeline.chunk_size,
            disabled=True,
            help="Size of text chunks (requires re-ingestion)"
        )
    
    st.divider()
    
    # Danger Zone
    st.subheader("⚠️ Danger Zone")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear All Documents", type="secondary", use_container_width=True):
            st.session_state.confirm_clear_docs = True
        
        if st.session_state.get("confirm_clear_docs", False):
            st.warning("⚠️ This will delete ALL documents!")
            if st.button("✅ Confirm Delete All", type="primary"):
                rag_pipeline.clear_collection()
                st.session_state.confirm_clear_docs = False
                st.success("All documents cleared!")
                st.rerun()
    
    with col2:
        if st.button("🔄 Reset Conversation", type="secondary", use_container_width=True):
            rag_pipeline.clear_conversation()
            if "messages" in st.session_state:
                st.session_state.messages = []
            st.success("Conversation reset!")
    
    st.divider()
    
    # System Info
    st.subheader("ℹ️ System Information")
    
    stats = rag_pipeline.get_stats()
    
    st.json(stats)