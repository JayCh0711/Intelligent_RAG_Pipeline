"""Search page for semantic search."""

import streamlit as st
from ui.components.search import (
    render_search_box,
    render_search_filters,
    render_search_results,
)


def render_search_page(rag_pipeline):
    """Render the search page."""
    
    st.title("🔍 Semantic Search")
    st.markdown("Search through your documents using natural language.")
    
    # Check if documents exist
    sources = rag_pipeline.get_sources()
    if not sources:
        st.warning(
            "⚠️ No documents found! Please upload documents first."
        )
        return
    
    # Search input
    query = render_search_box()
    
    # Filters
    top_k, filter_source = render_search_filters(sources)
    
    # Search button
    col1, col2 = st.columns([3, 1])
    
    with col1:
        search_clicked = st.button(
            "🔍 Search",
            type="primary",
            use_container_width=True
        )
    
    with col2:
        if st.button("🔄 Clear", use_container_width=True):
            st.rerun()
    
    st.divider()
    
    # Perform search
    if search_clicked and query:
        with st.spinner("Searching..."):
            try:
                results = rag_pipeline.search_only(
                    query=query,
                    top_k=top_k,
                    filter_source=filter_source,
                )
                
                render_search_results(results)
                
            except Exception as e:
                st.error(f"❌ Search error: {str(e)}")
    
    elif search_clicked and not query:
        st.warning("Please enter a search query.")