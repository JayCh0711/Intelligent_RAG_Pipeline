"""Chat interface components."""

import streamlit as st
from typing import List, Dict


def render_chat_message(role: str, content: str, sources: List[Dict] = None):
    """Render a single chat message."""
    
    if role == "user":
        with st.chat_message("user", avatar="👤"):
            st.markdown(content)
    else:
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(content)
            
            # Show sources if available
            if sources:
                with st.expander(f"📚 Sources ({len(sources)})", expanded=False):
                    for source in sources:
                        source_file = source.get("source_file", "Unknown")
                        score = source.get("similarity_score", 0)
                        preview = source.get("content_preview", "")[:100]
                        
                        st.markdown(
                            f"""
                            **{source_file}** (Score: {score:.2f})
                            
                            > {preview}...
                            
                            ---
                            """
                        )


def render_chat_input():
    """Render the chat input box."""
    return st.chat_input("Ask a question about your documents...")


def render_chat_history(messages: List[Dict]):
    """Render the full chat history."""
    for msg in messages:
        render_chat_message(
            role=msg["role"],
            content=msg["content"],
            sources=msg.get("sources", [])
        )


def render_mode_selector():
    """Render response mode selector."""
    return st.selectbox(
        "Response Mode",
        options=["concise", "detailed", "bullet_points", "eli5", "technical"],
        index=0,
        help="Choose how the AI should format its response"
    )


def render_settings_expander():
    """Render chat settings in an expander."""
    with st.expander("⚙️ Chat Settings", expanded=False):
        col1, col2 = st.columns(2)
        
        with col1:
            mode = st.selectbox(
                "Response Mode",
                options=["concise", "detailed", "bullet_points", "eli5", "technical"],
                index=0,
            )
            
            top_k = st.slider(
                "Number of Sources",
                min_value=1,
                max_value=10,
                value=3,
            )
        
        with col2:
            include_sources = st.checkbox("Show Sources", value=True)
            use_history = st.checkbox("Use Conversation History", value=True)
        
        return {
            "mode": mode,
            "top_k": top_k,
            "include_sources": include_sources,
            "use_history": use_history,
        }