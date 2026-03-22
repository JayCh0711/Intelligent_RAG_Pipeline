"""
Document Intelligence System - Streamlit UI
Clean, optimized version for CPU.
"""

import streamlit as st
import sys
import time
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

st.set_page_config(page_title="DocIntel", page_icon="🔗", layout="wide")


# ════════════════════════════════════════════════════════════
# LOAD MODELS (cached - only runs once)
# ════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner="🚀 Loading AI models... (1-2 min first time)")
def load_all():
    from config.settings import settings
    from src.document_loader import DocumentLoader
    from src.text_processor import TextChunker
    from src.embeddings import EmbeddingManager
    from src.vector_store import ChromaStore
    from src.llm import LLMManager
    
    settings.ensure_directories()
    
    loader = DocumentLoader()
    chunker = TextChunker(chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)
    embedder = EmbeddingManager(model_name=settings.EMBEDDING_MODEL_NAME, cache_dir=str(settings.MODEL_CACHE_DIR))
    vector_store = ChromaStore(persist_dir=str(settings.VECTOR_STORE_DIR), collection_name=settings.COLLECTION_NAME)
    llm = LLMManager(
        model_name=settings.LLM_MODEL_NAME,
        cache_dir=str(settings.MODEL_CACHE_DIR),
        max_new_tokens=settings.MAX_NEW_TOKENS,
        temperature=settings.TEMPERATURE,
    )
    
    return {
        "loader": loader, "chunker": chunker, "embedder": embedder,
        "vector_store": vector_store, "llm": llm, "settings": settings,
    }


components = load_all()


# ════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════

def do_query(question, top_k=2, mode="concise"):
    """Smart query - handles greetings + document questions."""
    
    embedder = components["embedder"]
    vector_store = components["vector_store"]
    llm = components["llm"]
    
    # ── Handle greetings/casual messages ──────────────────
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon", 
                 "good evening", "howdy", "sup", "what's up", "thanks",
                 "thank you", "bye", "goodbye", "ok", "okay"]
    
    question_lower = question.strip().lower().rstrip("!.?")
    
    if question_lower in greetings:
        greeting_responses = {
            "hi": "Hello! 👋 I'm your Document Intelligence Assistant. Ask me anything about your uploaded documents!",
            "hello": "Hi there! 👋 I'm ready to help you with your documents. What would you like to know?",
            "hey": "Hey! 👋 How can I help you with your documents today?",
            "good morning": "Good morning! ☀️ Ready to answer questions about your documents.",
            "good afternoon": "Good afternoon! Ready to help with your documents.",
            "good evening": "Good evening! What would you like to know about your documents?",
            "thanks": "You're welcome! 😊 Feel free to ask more questions.",
            "thank you": "You're welcome! 😊 Let me know if you have more questions.",
            "bye": "Goodbye! 👋 Come back anytime you need help with your documents.",
            "goodbye": "Goodbye! 👋 Have a great day!",
            "ok": "Let me know if you have any questions about your documents! 😊",
            "okay": "Sure! Feel free to ask anything about your documents! 😊",
        }
        
        answer = greeting_responses.get(
            question_lower,
            "Hello! 👋 I'm your document assistant. Ask me questions about your uploaded documents!"
        )
        
        return {
            "answer": answer,
            "sources": [],
            "confidence": 1.0,
            "time": 0,
        }
    
    # ── Handle too-short or vague queries ─────────────────
    if len(question.split()) < 3:
        return {
            "answer": f"Could you please ask a more specific question about your documents? "
                      f"For example:\n"
                      f"- 'What is machine learning?'\n"
                      f"- 'Summarize the main points of my document'\n"
                      f"- 'What does the document say about Python?'",
            "sources": [],
            "confidence": 0,
            "time": 0,
        }
    
    # ── Actual RAG query ──────────────────────────────────
    results = vector_store.search_by_text(
        query_text=question,
        embedding_manager=embedder,
        n_results=top_k,
    )
    
    if not results:
        return {
            "answer": "I couldn't find any relevant information in your documents. "
                      "Try uploading more documents or rephrasing your question.",
            "sources": [],
            "confidence": 0,
            "time": 0,
        }
    
    # Check if results are actually relevant (confidence threshold)
    confidence = sum(r["similarity_score"] for r in results) / len(results)
    
    if confidence < 0.3:
        return {
            "answer": f"I couldn't find relevant information about '{question}' in your documents. "
                      f"The closest matches had very low relevance (confidence: {confidence:.2f}). "
                      f"Try rephrasing or make sure relevant documents are uploaded.",
            "sources": [],
            "confidence": confidence,
            "time": 0,
        }
    
    # Get context chunks
    context_chunks = [r["content"] for r in results]
    
    # Build focused prompt
    mode_map = {
        "concise": "Give a SHORT answer in 2-3 sentences maximum.",
        "detailed": "Provide a thorough, detailed answer.",
        "bullet_points": "Answer using short bullet points.",
    }
    
    system_prompt = f"""You are a helpful document assistant. 
    
RULES:
1. ONLY answer based on the context provided below
2. Do NOT make up information
3. Do NOT reference "Document 1" or "Document 2" - just answer naturally
4. If the context doesn't answer the question, say "I don't have that information in the documents"
5. {mode_map.get(mode, mode_map['concise'])}"""
    
    start = time.time()
    answer = llm.generate_with_context(
        question=question,
        context_chunks=context_chunks,
        system_prompt=system_prompt,
        max_new_tokens=150,
    )
    elapsed = time.time() - start
    
    # Clean up answer
    answer = clean_answer(answer)
    
    sources = [
        {
            "file": r["metadata"].get("source_filename", "Unknown"),
            "score": r["similarity_score"],
            "preview": r["content"][:120],
        }
        for r in results
    ]
    
    return {
        "answer": answer,
        "sources": sources,
        "confidence": round(confidence, 2),
        "time": round(elapsed, 1),
    }


def clean_answer(answer):
    """Clean up LLM response."""
    
    # Remove common artifacts
    remove_phrases = [
        "Based on the provided context,",
        "Based on the context provided,",
        "Based on the context,",
        "According to the provided context,",
        "According to the context,",
        "From the context provided,",
        "From the provided documents,",
        "Based on the documents,",
        "The context states that",
        "The context mentions that",
    ]
    
    for phrase in remove_phrases:
        if answer.startswith(phrase):
            answer = answer[len(phrase):].strip()
            # Capitalize first letter
            if answer:
                answer = answer[0].upper() + answer[1:]
    
    # Remove "Document 1", "Document 2" references
    import re
    answer = re.sub(r'\[?Document\s*\d+\]?:?\s*', '', answer)
    answer = re.sub(r'document\s*\d+', 'the document', answer, flags=re.IGNORECASE)
    
    return answer.strip()

def do_ingest_file(file_path):
    doc = components["loader"].load_file(str(file_path))
    if not doc:
        return None
    chunks = components["chunker"].chunk_document(doc)
    embedded = components["embedder"].embed_chunks(chunks)
    result = components["vector_store"].add_documents(embedded)
    return {"chunks": len(chunks), "added": result.get("added", 0)}


def do_ingest_text(text, name):
    meta = {"source_filename": name}
    chunks = components["chunker"].chunk_text(text, doc_id=name, metadata=meta)
    embedded = components["embedder"].embed_chunks(chunks)
    result = components["vector_store"].add_documents(embedded)
    return {"chunks": len(chunks), "added": result.get("added", 0)}


def do_search(query, top_k=5):
    return components["vector_store"].search_by_text(
        query_text=query, embedding_manager=components["embedder"], n_results=top_k,
    )


def get_sources():
    return components["vector_store"].list_sources()


def get_count():
    return components["vector_store"].get_collection_info()["total_documents"]


# ════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔗 DocIntel")
    st.caption("AI Document Assistant")
    st.divider()
    
    page = st.radio("Navigate", ["💬 Chat", "📄 Documents", "🔍 Search", "📊 Info"], label_visibility="collapsed")
    
    st.divider()
    st.metric("Chunks in DB", get_count())
    st.metric("Sources", len(get_sources()))
    
    sources = get_sources()
    if sources:
        with st.expander("📁 Sources"):
            for s in sources:
                st.caption(f"• {s}")
    
    st.divider()
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ════════════════════════════════════════════════════════════
# 💬 CHAT PAGE
# ════════════════════════════════════════════════════════════

if page == "💬 Chat":
    st.title("💬 Chat with Documents")
    
    if not get_sources():
        st.warning("⚠️ No documents yet! Go to 📄 Documents to upload files first.")
        st.stop()
    
    # Settings
    with st.expander("⚙️ Settings"):
        col1, col2 = st.columns(2)
        mode = col1.selectbox("Mode", ["concise", "detailed", "bullet_points"])
        top_k = col2.slider("Sources", 1, 5, 2)
    
    st.info("💡 Tip: On CPU, responses take ~20-50 seconds. Be patient!")
    
    # Init messages
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Show history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander(f"📚 Sources ({len(msg['sources'])})"):
                    for s in msg["sources"]:
                        st.markdown(f"**{s['file']}** ({s['score']:.2f})")
    
    # Input
    if prompt := st.chat_input("Ask something..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking... (this takes ~20-50 sec on CPU)"):
                result = do_query(prompt, top_k=top_k, mode=mode)
            
            st.markdown(result["answer"])
            
            if result["sources"]:
                with st.expander(f"📚 Sources ({len(result['sources'])})"):
                    for s in result["sources"]:
                        st.markdown(f"**{s['file']}** ({s['score']:.2f})")
                        st.caption(s["preview"])
            
            st.caption(f"⏱️ {result['time']}s | Confidence: {result['confidence']}")
        
        st.session_state.messages.append({
            "role": "assistant", "content": result["answer"], "sources": result["sources"],
        })


# ════════════════════════════════════════════════════════════
# 📄 DOCUMENTS PAGE
# ════════════════════════════════════════════════════════════

elif page == "📄 Documents":
    st.title("📄 Documents")
    
    tab1, tab2, tab3 = st.tabs(["📤 Upload", "📝 Paste Text", "📚 Manage"])
    
    with tab1:
        files = st.file_uploader("Upload files", type=["pdf", "txt", "docx"], accept_multiple_files=True)
        
        if files and st.button("🚀 Process", type="primary"):
            for f in files:
                with st.spinner(f"Processing {f.name}..."):
                    path = components["settings"].DATA_DIR / f.name
                    with open(path, "wb") as fp:
                        fp.write(f.getbuffer())
                    res = do_ingest_file(path)
                    if res:
                        st.success(f"✅ {f.name}: {res['chunks']} chunks")
                    else:
                        st.error(f"❌ {f.name}: failed")
            st.balloons()
    
    with tab2:
        name = st.text_input("Name", placeholder="my_notes.txt")
        text = st.text_area("Content", height=200)
        if st.button("💾 Add") and name and text:
            with st.spinner("Processing..."):
                res = do_ingest_text(text, name)
            st.success(f"✅ {res['chunks']} chunks added")
    
    with tab3:
        srcs = get_sources()
        if not srcs:
            st.info("No documents yet")
        else:
            for s in srcs:
                c1, c2 = st.columns([4, 1])
                c1.write(f"📄 {s}")
                if c2.button("🗑️", key=f"d_{s}"):
                    components["vector_store"].delete_by_source(s)
                    st.rerun()
        
        st.divider()
        if st.button("⚠️ Delete ALL"):
            components["vector_store"].delete_collection()
            st.rerun()


# ════════════════════════════════════════════════════════════
# 🔍 SEARCH PAGE
# ════════════════════════════════════════════════════════════

elif page == "🔍 Search":
    st.title("🔍 Search")
    
    if not get_sources():
        st.warning("⚠️ No documents yet!")
        st.stop()
    
    q = st.text_input("Search", placeholder="Type search query...")
    k = st.slider("Results", 1, 10, 5)
    
    if st.button("🔍 Search", type="primary") and q:
        with st.spinner("Searching..."):
            results = do_search(q, top_k=k)
        if results:
            for r in results:
                score = r["similarity_score"]
                src = r["metadata"].get("source_filename", "?")
                icon = "🟢" if score > 0.7 else "🟡" if score > 0.4 else "🔴"
                with st.expander(f"{icon} {src} | Score: {score:.3f}"):
                    st.write(r["content"])
        else:
            st.info("No results found")


# ════════════════════════════════════════════════════════════
# 📊 INFO PAGE
# ════════════════════════════════════════════════════════════

elif page == "📊 Info":
    st.title("📊 System Info")
    
    c1, c2, c3 = st.columns(3)
    c1.metric("Chunks", get_count())
    c2.metric("Sources", len(get_sources()))
    c3.metric("Messages", len(st.session_state.get("messages", [])))
    
    st.divider()
    st.subheader("🤖 Models")
    st.code(f"Embedding: {components['embedder'].model_name}\nLLM: {components['llm'].model_name}\nDevice: {components['llm']._device}")
    
    st.subheader("📁 Sources")
    for s in get_sources():
        st.write(f"• {s}")
    
    st.divider()
    st.subheader("⚡ Performance Tips")
    st.markdown("""
    - **CPU Speed:** ~1-2 tokens/sec (20-50 sec per answer)
    - **GPU Speed:** ~20-50 tokens/sec (2-5 sec per answer)
    - **To speed up:** Use shorter responses (concise mode)
    - **To speed up:** Reduce "Sources" slider to 1-2
    """)