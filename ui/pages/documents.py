"""Documents management page."""

import streamlit as st
from ui.components.document_upload import (
    render_upload_section,
    render_text_input_section,
    render_document_list,
    render_bulk_actions,
)
from pathlib import Path


def render_documents_page(rag_pipeline, data_dir: Path):
    """Render the documents management page."""
    
    st.title("📄 Document Management")
    st.markdown("Upload, manage, and organize your documents.")
    
    # Tabs for different sections
    tab1, tab2, tab3 = st.tabs(["📤 Upload", "📝 Add Text", "📚 Manage"])
    
    with tab1:
        render_upload_section(rag_pipeline, data_dir)
    
    with tab2:
        render_text_input_section(rag_pipeline)
    
    with tab3:
        render_document_list(rag_pipeline)
        st.divider()
        render_bulk_actions(rag_pipeline)