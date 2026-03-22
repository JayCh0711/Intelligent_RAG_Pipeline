"""Chat page for conversational Q&A."""

import streamlit as st
from ui.components.chat import (
    render_chat_message,
    render_chat_history,
    render_settings_expander,
)


def render_chat_page(rag_pipeline):
    """Render the main chat page."""
    
    st.title("💬 Chat with Your Documents")
    st.markdown("Ask questions about your documents and get AI-powered answers.")
    
    # Check if documents exist
    sources = rag_pipeline.get_sources()
    if not sources:
        st.warning(
            "⚠️ No documents found! Please upload documents first in the Documents page."
        )
        return
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Chat settings
    settings = render_settings_expander()
    
    st.divider()
    
    # Chat history container
    chat_container = st.container()
    
    with chat_container:
        render_chat_history(st.session_state.messages)
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
        })
        
        # Display user message
        with chat_container:
            render_chat_message("user", prompt)
        
        # Generate response
        with chat_container:
            with st.chat_message("assistant", avatar="🤖"):
                with st.spinner("Thinking..."):
                    try:
                        # Query RAG pipeline
                        if settings["use_history"]:
                            response = rag_pipeline.query_with_history(
                                question=prompt,
                                mode=settings["mode"],
                                top_k=settings["top_k"],
                            )
                        else:
                            response = rag_pipeline.query(
                                question=prompt,
                                mode=settings["mode"],
                                top_k=settings["top_k"],
                                include_sources=settings["include_sources"],
                            )
                        
                        # Display answer
                        st.markdown(response.answer)
                        
                        # Display sources
                        if settings["include_sources"] and response.sources:
                            with st.expander(
                                f"📚 Sources ({len(response.sources)})",
                                expanded=False
                            ):
                                for source in response.sources:
                                    st.markdown(
                                        f"**{source['source_file']}** "
                                        f"(Score: {source['similarity_score']:.2f})"
                                    )
                                    st.caption(source.get("content_preview", "")[:150] + "...")
                                    st.divider()
                        
                        # Display metadata
                        col1, col2, col3 = st.columns(3)
                        col1.caption(f"⏱️ {response.processing_time:.2f}s")
                        col2.caption(f"📊 Confidence: {response.confidence_score:.2f}")
                        col3.caption(f"📄 Sources: {response.num_sources_used}")
                        
                        # Add to history
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": response.answer,
                            "sources": response.sources,
                        })
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"Sorry, I encountered an error: {str(e)}",
                        })
    
    # Quick action buttons
    st.divider()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            rag_pipeline.clear_conversation()
            st.rerun()
    
    with col2:
        if st.button("💾 Export Chat", use_container_width=True):
            # Export as markdown
            chat_export = "\n\n".join([
                f"**{msg['role'].upper()}:** {msg['content']}"
                for msg in st.session_state.messages
            ])
            st.download_button(
                label="📥 Download",
                data=chat_export,
                file_name="chat_export.md",
                mime="text/markdown",
            )
    
    with col3:
        st.metric("Messages", len(st.session_state.messages))