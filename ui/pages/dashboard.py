"""Dashboard page with system statistics and overview."""

import streamlit as st


def render_dashboard_page(rag_pipeline):
    """Render the dashboard page."""
    
    st.title("📊 Dashboard")
    st.markdown("System overview and statistics.")
    
    # Get stats
    stats = rag_pipeline.get_stats()
    collection_info = rag_pipeline.get_collection_info()
    
    # Main metrics
    st.subheader("📈 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="📄 Documents",
            value=stats.get("documents_in_store", 0),
        )
    
    with col2:
        st.metric(
            label="❓ Total Queries",
            value=stats.get("total_queries", 0),
        )
    
    with col3:
        st.metric(
            label="📁 Sources",
            value=len(stats.get("sources", [])),
        )
    
    with col4:
        st.metric(
            label="💬 Chat Turns",
            value=stats.get("conversation_turns", 0),
        )
    
    st.divider()
    
    # Two columns for detailed info
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🗄️ Vector Store")
        
        st.markdown(
            f"""
            | Property | Value |
            |----------|-------|
            | Collection | `{collection_info.get('collection_name', 'N/A')}` |
            | Documents | `{collection_info.get('total_documents', 0)}` |
            | Persist Dir | `{collection_info.get('persist_dir', 'N/A')}` |
            """
        )
    
    with col2:
        st.subheader("🤖 Models")
        
        st.markdown(
            f"""
            | Model | Name |
            |-------|------|
            | Embeddings | `{stats.get('embedding_model', 'N/A')}` |
            | LLM | `{stats.get('llm_model', 'N/A')}` |
            """
        )
    
    st.divider()
    
    # Sources list
    st.subheader("📚 Ingested Sources")
    
    sources = stats.get("sources", [])
    
    if sources:
        for i, source in enumerate(sources, 1):
            st.markdown(f"{i}. 📄 `{source}`")
    else:
        st.info("No documents ingested yet.")
    
    st.divider()
    
    # Quick Test
    st.subheader("🧪 Quick Test")
    
    test_query = st.text_input(
        "Test Query",
        placeholder="Enter a test query to verify the system...",
    )
    
    if st.button("🚀 Run Test", type="primary"):
        if test_query:
            with st.spinner("Testing..."):
                try:
                    response = rag_pipeline.query(
                        question=test_query,
                        mode="concise",
                        top_k=2,
                    )
                    
                    st.success("✅ System working correctly!")
                    
                    with st.expander("📋 Test Results", expanded=True):
                        st.markdown(f"**Query:** {test_query}")
                        st.markdown(f"**Answer:** {response.answer}")
                        st.markdown(f"**Confidence:** {response.confidence_score:.2f}")
                        st.markdown(f"**Time:** {response.processing_time:.2f}s")
                        st.markdown(f"**Sources Used:** {response.num_sources_used}")
                        
                except Exception as e:
                    st.error(f"❌ Test failed: {str(e)}")
        else:
            st.warning("Please enter a test query.")