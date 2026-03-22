"""Document upload and management components."""

import streamlit as st
from pathlib import Path
import tempfile
import os


def render_upload_section(rag_pipeline, data_dir: Path):
    """Render the document upload section."""
    
    st.subheader("📤 Upload Documents")
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, DOCX"
    )
    
    if uploaded_files:
        st.info(f"📁 {len(uploaded_files)} file(s) selected")
        
        if st.button("🚀 Upload & Process", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing: {uploaded_file.name}")
                
                # Save to temp file
                temp_path = data_dir / uploaded_file.name
                
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Ingest
                try:
                    result = rag_pipeline.ingest_file(str(temp_path))
                    results.append({
                        "file": uploaded_file.name,
                        "status": "✅ Success",
                        "chunks": result.get("chunks_created", 0),
                    })
                except Exception as e:
                    results.append({
                        "file": uploaded_file.name,
                        "status": f"❌ Error: {str(e)}",
                        "chunks": 0,
                    })
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.empty()
            progress_bar.empty()
            
            # Show results
            st.success(f"Processed {len(results)} files!")
            
            for result in results:
                st.markdown(
                    f"- **{result['file']}**: {result['status']} "
                    f"({result['chunks']} chunks)"
                )
            
            st.rerun()


def render_text_input_section(rag_pipeline):
    """Render the direct text input section."""
    
    st.subheader("📝 Add Text Directly")
    
    with st.form("text_input_form"):
        source_name = st.text_input(
            "Source Name",
            placeholder="e.g., my_notes.txt",
            help="A name to identify this content"
        )
        
        text_content = st.text_area(
            "Text Content",
            height=200,
            placeholder="Paste your text content here..."
        )
        
        submitted = st.form_submit_button("💾 Add Text", use_container_width=True)
        
        if submitted:
            if not source_name or not text_content:
                st.error("Please provide both a source name and text content.")
            else:
                try:
                    result = rag_pipeline.ingest_text(
                        text=text_content,
                        source_name=source_name,
                    )
                    st.success(
                        f"✅ Added '{source_name}' with {result.get('chunks_created', 0)} chunks!"
                    )
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")


def render_document_list(rag_pipeline):
    """Render the list of ingested documents."""
    
    st.subheader("📚 Ingested Documents")
    
    sources = rag_pipeline.get_sources()
    
    if not sources:
        st.info("No documents have been ingested yet. Upload some documents above!")
        return
    
    for source in sources:
        col1, col2 = st.columns([4, 1])
        
        with col1:
            st.markdown(f"📄 **{source}**")
        
        with col2:
            if st.button("🗑️", key=f"delete_{source}", help=f"Delete {source}"):
                try:
                    rag_pipeline._vector_store.delete_by_source(source)
                    st.success(f"Deleted '{source}'")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {str(e)}")


def render_bulk_actions(rag_pipeline):
    """Render bulk action buttons."""
    
    st.subheader("🔧 Bulk Actions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🗑️ Clear All Documents", use_container_width=True):
            if st.session_state.get("confirm_clear", False):
                rag_pipeline.clear_collection()
                st.session_state.confirm_clear = False
                st.success("All documents cleared!")
                st.rerun()
            else:
                st.session_state.confirm_clear = True
                st.warning("Click again to confirm deletion of ALL documents")
    
    with col2:
        # Ingest from directory
        dir_path = st.text_input("Directory Path", placeholder="./data/documents")
        if st.button("📁 Ingest Directory", use_container_width=True):
            if dir_path and Path(dir_path).exists():
                with st.spinner("Ingesting..."):
                    result = rag_pipeline.ingest_directory(dir_path)
                    st.success(
                        f"✅ Ingested {result.get('documents_processed', 0)} documents "
                        f"({result.get('total_chunks', 0)} chunks)"
                    )
                    st.rerun()
            else:
                st.error("Please enter a valid directory path")