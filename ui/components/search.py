"""Search interface components."""

import streamlit as st
from typing import List, Dict


def render_search_box():
    """Render the search input box."""
    return st.text_input(
        "🔍 Search Query",
        placeholder="Enter your search query...",
        help="Semantic search across all documents"
    )


def render_search_filters(sources: List[str]):
    """Render search filter options."""
    
    col1, col2 = st.columns(2)
    
    with col1:
        top_k = st.slider(
            "Number of Results",
            min_value=1,
            max_value=20,
            value=5,
        )
    
    with col2:
        filter_source = st.selectbox(
            "Filter by Source",
            options=["All Sources"] + sources,
            index=0,
        )
        
        if filter_source == "All Sources":
            filter_source = None
    
    return top_k, filter_source


def render_search_results(results: List[Dict]):
    """Render search results."""
    
    if not results:
        st.info("No results found. Try a different query.")
        return
    
    st.subheader(f"📊 Found {len(results)} Results")
    
    for result in results:
        rank = result.get("rank", 0)
        content = result.get("content", "")
        source_file = result.get("metadata", {}).get("source_filename", "Unknown")
        score = result.get("similarity_score", 0)
        
        # Score color
        if score >= 0.7:
            score_color = "🟢"
        elif score >= 0.4:
            score_color = "🟡"
        else:
            score_color = "🔴"
        
        with st.expander(
            f"#{rank} | {score_color} Score: {score:.4f} | 📄 {source_file}",
            expanded=(rank <= 3)
        ):
            st.markdown(content)
            
            # Metadata
            st.divider()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.caption(f"**Chunk ID:** {result.get('chunk_id', 'N/A')}")
            
            with col2:
                st.caption(f"**Source:** {source_file}")
            
            with col3:
                st.caption(f"**Score:** {score:.4f}")