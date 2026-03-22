"""Sidebar component for navigation and status."""

import streamlit as st


def render_sidebar(rag_pipeline):
    """Render the sidebar with navigation and system info."""
    
    with st.sidebar:
        # Logo and Title
        st.markdown(
            """
            <div style="text-align: center; padding: 1rem 0;">
                <h1 style="margin: 0;">🔗</h1>
                <h3 style="margin: 0;">Document Intelligence</h3>
                <p style="color: #888; font-size: 0.8rem;">AI-Powered RAG System</p>
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.divider()
        
        # Navigation
        st.subheader("📍 Navigation")
        
        page = st.radio(
            "Go to",
            options=[
                "💬 Chat",
                "📄 Documents",
                "🔍 Search",
                "📊 Dashboard",
                "⚙️ Settings",
            ],
            label_visibility="collapsed",
        )
        
        st.divider()
        
        # System Status
        st.subheader("📊 System Status")
        
        if rag_pipeline:
            stats = rag_pipeline.get_stats()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    label="Documents",
                    value=stats.get("documents_in_store", 0),
                )
            
            with col2:
                st.metric(
                    label="Queries",
                    value=stats.get("total_queries", 0),
                )
            
            # Sources
            sources = stats.get("sources", [])
            if sources:
                with st.expander(f"📁 Sources ({len(sources)})"):
                    for source in sources:
                        st.text(f"• {source}")
            else:
                st.info("No documents ingested yet")
        else:
            st.warning("RAG Pipeline not initialized")
        
        st.divider()
        
        # Quick Actions
        st.subheader("⚡ Quick Actions")
        
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            if rag_pipeline:
                rag_pipeline.clear_conversation()
                if "messages" in st.session_state:
                    st.session_state.messages = []
                st.success("Chat history cleared!")
                st.rerun()
        
        if st.button("🔄 Refresh Stats", use_container_width=True):
            st.rerun()
        
        st.divider()
        
        # Footer
        st.markdown(
            """
            <div style="text-align: center; color: #888; font-size: 0.75rem;">
                <p>Built with ❤️ using</p>
                <p>🦙 TinyLlama • 🤗 HuggingFace</p>
                <p>🗄️ ChromaDB • ⚡ Streamlit</p>
            </div>
            """,
            unsafe_allow_html=True
        )
    
    return page