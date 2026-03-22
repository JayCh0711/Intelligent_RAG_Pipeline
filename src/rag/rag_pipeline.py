"""
RAG Pipeline Module
Combines all components into a unified Retrieval-Augmented Generation system.

Features:
    - End-to-end question answering with source attribution
    - Document ingestion pipeline (load → chunk → embed → store)
    - Configurable retrieval parameters
    - Multiple response modes (concise, detailed, bullet points)
    - Conversation history support
    - Source tracking and citation
"""

from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import time

# Import all our modules
from src.document_loader import DocumentLoader
from src.text_processor import TextChunker
from src.embeddings import EmbeddingManager
from src.vector_store import ChromaStore
from src.llm import LLMManager


@dataclass
class RAGResponse:
    """Structured response from RAG pipeline."""
    
    answer: str
    sources: List[Dict] = field(default_factory=list)
    query: str = ""
    confidence_score: float = 0.0
    processing_time: float = 0.0
    tokens_generated: int = 0
    
    # Metadata
    num_sources_used: int = 0
    model_used: str = ""
    timestamp: str = ""
    
    def __post_init__(self):
        self.timestamp = datetime.now().isoformat()
        self.num_sources_used = len(self.sources)
    
    def to_dict(self) -> Dict:
        """Convert response to dictionary."""
        return {
            "answer": self.answer,
            "query": self.query,
            "sources": self.sources,
            "confidence_score": self.confidence_score,
            "num_sources_used": self.num_sources_used,
            "processing_time": self.processing_time,
            "tokens_generated": self.tokens_generated,
            "model_used": self.model_used,
            "timestamp": self.timestamp,
        }
    
    def __repr__(self):
        return (
            f"RAGResponse(query='{self.query[:30]}...', "
            f"sources={self.num_sources_used}, "
            f"time={self.processing_time:.2f}s)"
        )


@dataclass
class ConversationTurn:
    """Single turn in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    sources: List[Dict] = field(default_factory=list)
    timestamp: str = ""
    
    def __post_init__(self):
        self.timestamp = datetime.now().isoformat()


class RAGPipeline:
    """
    Complete RAG Pipeline for document-based question answering.
    
    Orchestrates all components:
        - DocumentLoader: Load documents
        - TextChunker: Split into chunks
        - EmbeddingManager: Create embeddings
        - ChromaStore: Store and search vectors
        - LLMManager: Generate responses
    
    Usage:
        # Initialize
        rag = RAGPipeline()
        
        # Ingest documents
        rag.ingest_documents("./data/documents/")
        
        # Ask questions
        response = rag.query("What is machine learning?")
        print(response.answer)
        print(response.sources)
    """
    
    # Response mode templates
    RESPONSE_MODES = {
        "concise": "Answer the question concisely in 2-3 sentences.",
        "detailed": "Provide a detailed and comprehensive answer.",
        "bullet_points": "Answer using clear bullet points.",
        "eli5": "Explain like I'm 5 years old, using simple terms.",
        "technical": "Provide a technical, detailed answer suitable for experts.",
    }
    
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        persist_dir: str = "./data/vector_store",
        collection_name: str = "document_intelligence",
        cache_dir: str = "./data/model_cache",
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        top_k: int = 3,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ):
        """
        Initialize RAG Pipeline.
        
        Args:
            embedding_model: HuggingFace embedding model name.
            llm_model: HuggingFace LLM model name.
            persist_dir: Directory for vector store persistence.
            collection_name: Name of the vector collection.
            cache_dir: Directory for model caching.
            chunk_size: Size of text chunks.
            chunk_overlap: Overlap between chunks.
            top_k: Number of chunks to retrieve.
            max_new_tokens: Max tokens for LLM generation.
            temperature: LLM temperature setting.
        """
        print("=" * 60)
        print("🔗 RAG PIPELINE INITIALIZATION")
        print("=" * 60)
        
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        
        # Conversation history
        self._conversation_history: List[ConversationTurn] = []
        
        # Statistics
        self._total_queries = 0
        self._total_documents_ingested = 0
        
        # Initialize components
        print("\n📦 Loading components...\n")
        
        # 1. Document Loader
        self._loader = DocumentLoader()
        
        # 2. Text Chunker
        self._chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            strategy="recursive",
        )
        
        # 3. Embedding Manager
        print()
        self._embedder = EmbeddingManager(
            model_name=embedding_model,
            cache_dir=cache_dir,
        )
        
        # 4. Vector Store
        print()
        self._vector_store = ChromaStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )
        
        # 5. LLM Manager
        print()
        self._llm = LLMManager(
            model_name=llm_model,
            cache_dir=cache_dir,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        
        print("\n" + "=" * 60)
        print("✅ RAG Pipeline Ready!")
        print("=" * 60 + "\n")
    
    # ══════════════════════════════════════════════════════════
    # DOCUMENT INGESTION
    # ══════════════════════════════════════════════════════════
    
    def ingest_file(self, file_path: str) -> Dict:
        """
        Ingest a single document into the RAG system.
        
        Args:
            file_path: Path to the document file.
            
        Returns:
            Dict with ingestion statistics.
        """
        print(f"\n📄 Ingesting: {file_path}")
        start_time = time.time()
        
        # Load document
        doc = self._loader.load_file(file_path)
        if not doc:
            return {"success": False, "error": "Failed to load document"}
        
        # Chunk
        chunks = self._chunker.chunk_document(doc)
        
        # Embed
        embedded_chunks = self._embedder.embed_chunks(chunks)
        
        # Store
        result = self._vector_store.add_documents(embedded_chunks)
        
        elapsed = time.time() - start_time
        self._total_documents_ingested += 1
        
        return {
            "success": True,
            "file": file_path,
            "chunks_created": len(chunks),
            "chunks_stored": result.get("added", 0),
            "duplicates_skipped": result.get("duplicates", 0),
            "processing_time": round(elapsed, 2),
        }
    
    def ingest_directory(self, dir_path: str) -> Dict:
        """
        Ingest all documents from a directory.
        
        Args:
            dir_path: Path to the directory.
            
        Returns:
            Dict with ingestion statistics.
        """
        print(f"\n📁 Ingesting directory: {dir_path}")
        start_time = time.time()
        
        # Load all documents
        documents = self._loader.load_directory(dir_path)
        
        if not documents:
            return {"success": False, "error": "No documents found"}
        
        # Chunk all documents
        all_chunks = self._chunker.chunk_documents(documents)
        
        # Embed all chunks
        embedded_chunks = self._embedder.embed_chunks(all_chunks)
        
        # Store all
        result = self._vector_store.add_documents(embedded_chunks)
        
        elapsed = time.time() - start_time
        self._total_documents_ingested += len(documents)
        
        return {
            "success": True,
            "directory": dir_path,
            "documents_processed": len(documents),
            "total_chunks": len(all_chunks),
            "chunks_stored": result.get("added", 0),
            "duplicates_skipped": result.get("duplicates", 0),
            "processing_time": round(elapsed, 2),
        }
    
    def ingest_text(
        self,
        text: str,
        source_name: str = "direct_input",
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Ingest raw text directly.
        
        Args:
            text: The text content to ingest.
            source_name: Name to identify this content.
            metadata: Additional metadata.
            
        Returns:
            Dict with ingestion statistics.
        """
        print(f"\n📝 Ingesting text: {source_name}")
        start_time = time.time()
        
        # Chunk the text
        meta = {"source_filename": source_name, **(metadata or {})}
        chunks = self._chunker.chunk_text(
            text=text,
            doc_id=source_name,
            metadata=meta,
        )
        
        # Embed
        embedded_chunks = self._embedder.embed_chunks(chunks)
        
        # Store
        result = self._vector_store.add_documents(embedded_chunks)
        
        elapsed = time.time() - start_time
        
        return {
            "success": True,
            "source": source_name,
            "chunks_created": len(chunks),
            "chunks_stored": result.get("added", 0),
            "processing_time": round(elapsed, 2),
        }
    
    # ══════════════════════════════════════════════════════════
    # QUERY / QUESTION ANSWERING
    # ══════════════════════════════════════════════════════════
    
    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        mode: str = "concise",
        filter_source: Optional[str] = None,
        include_sources: bool = True,
        system_prompt: Optional[str] = None,
    ) -> RAGResponse:
        """
        Query the RAG system with a question.
        
        Args:
            question: The user's question.
            top_k: Number of chunks to retrieve (overrides default).
            mode: Response mode ('concise', 'detailed', 'bullet_points', 'eli5', 'technical').
            filter_source: Only search within specific source file.
            include_sources: Whether to include source information in response.
            system_prompt: Custom system prompt (overrides mode).
            
        Returns:
            RAGResponse object with answer, sources, and metadata.
        """
        print(f"\n❓ Query: '{question}'")
        start_time = time.time()
        
        k = top_k or self.top_k
        
        # Step 1: Retrieve relevant chunks
        print(f"   🔍 Searching for relevant context (top {k})...")
        
        where_filter = None
        if filter_source:
            where_filter = {"source_filename": filter_source}
        
        search_results = self._vector_store.search_by_text(
            query_text=question,
            embedding_manager=self._embedder,
            n_results=k,
            where=where_filter,
        )
        
        if not search_results:
            return RAGResponse(
                answer="I couldn't find any relevant information to answer your question. "
                       "Please make sure documents have been ingested.",
                query=question,
                sources=[],
                confidence_score=0.0,
                processing_time=time.time() - start_time,
            )
        
        # Calculate confidence (average similarity of top results)
        confidence = sum(r["similarity_score"] for r in search_results) / len(search_results)
        
        # Step 2: Extract context chunks
        context_chunks = [r["content"] for r in search_results]
        
        print(f"   📚 Found {len(context_chunks)} relevant chunks (confidence: {confidence:.2f})")
        
        # Step 3: Build system prompt
        if system_prompt is None:
            mode_instruction = self.RESPONSE_MODES.get(mode, self.RESPONSE_MODES["concise"])
            system_prompt = f"""You are a helpful AI assistant that answers questions based on the provided context.

Instructions:
- {mode_instruction}
- Only use information from the provided context.
- If the context doesn't contain enough information, say so honestly.
- Be accurate and don't make up information.
"""
        
        # Step 4: Generate response
        print(f"   🦙 Generating response...")
        
        answer = self._llm.generate_with_context(
            question=question,
            context_chunks=context_chunks,
            system_prompt=system_prompt,
        )
        
        # Step 5: Build sources list
        sources = []
        if include_sources:
            for r in search_results:
                sources.append({
                    "chunk_id": r["chunk_id"],
                    "source_file": r["metadata"].get("source_filename", "unknown"),
                    "content_preview": r["content"][:150] + "...",
                    "similarity_score": r["similarity_score"],
                })
        
        elapsed = time.time() - start_time
        tokens = self._llm.count_tokens(answer)
        
        # Update statistics
        self._total_queries += 1
        
        # Add to conversation history
        self._conversation_history.append(ConversationTurn(
            role="user",
            content=question,
        ))
        self._conversation_history.append(ConversationTurn(
            role="assistant",
            content=answer,
            sources=sources,
        ))
        
        response = RAGResponse(
            answer=answer,
            sources=sources,
            query=question,
            confidence_score=round(confidence, 4),
            processing_time=round(elapsed, 2),
            tokens_generated=tokens,
            model_used=self._llm.model_name,
        )
        
        print(f"   ✅ Response generated in {elapsed:.2f}s")
        
        return response
    
    def query_with_history(
        self,
        question: str,
        use_last_n_turns: int = 3,
        **kwargs,
    ) -> RAGResponse:
        """
        Query with conversation history for context.
        
        Args:
            question: The user's question.
            use_last_n_turns: Number of previous turns to include.
            **kwargs: Additional arguments for query().
            
        Returns:
            RAGResponse object.
        """
        # Build context from history
        history_context = ""
        recent_turns = self._conversation_history[-(use_last_n_turns * 2):]
        
        if recent_turns:
            history_context = "\n\nPrevious conversation:\n"
            for turn in recent_turns:
                history_context += f"{turn.role.capitalize()}: {turn.content}\n"
        
        # Augment the question with history
        augmented_question = question
        if history_context:
            augmented_question = f"{history_context}\n\nCurrent question: {question}"
        
        return self.query(augmented_question, **kwargs)
    
    # ══════════════════════════════════════════════════════════
    # UTILITY METHODS
    # ══════════════════════════════════════════════════════════
    
    def search_only(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter_source: Optional[str] = None,
    ) -> List[Dict]:
        """
        Search without generating an answer (retrieval only).
        
        Args:
            query: Search query.
            top_k: Number of results.
            filter_source: Filter by source file.
            
        Returns:
            List of search results.
        """
        where_filter = None
        if filter_source:
            where_filter = {"source_filename": filter_source}
        
        return self._vector_store.search_by_text(
            query_text=query,
            embedding_manager=self._embedder,
            n_results=top_k or self.top_k,
            where=where_filter,
        )
    
    def summarize_document(
        self,
        source_filename: str,
        max_length: int = 200,
    ) -> str:
        """
        Generate a summary of a specific document.
        
        Args:
            source_filename: Name of the source file.
            max_length: Maximum length of summary in tokens.
            
        Returns:
            Summary text.
        """
        # Get all chunks from this source
        all_docs = self._vector_store.get_all_documents()
        source_chunks = [
            doc["content"]
            for doc in all_docs
            if doc.get("metadata", {}).get("source_filename") == source_filename
        ]
        
        if not source_chunks:
            return f"No content found for '{source_filename}'"
        
        # Combine chunks (limit to avoid context overflow)
        combined = "\n\n".join(source_chunks[:5])  # First 5 chunks
        
        # Generate summary
        prompt = f"Summarize the following document in a clear and concise way:\n\n{combined}"
        
        return self._llm.generate(
            prompt=prompt,
            system_prompt="You are a helpful assistant that creates clear, accurate summaries.",
            max_new_tokens=max_length,
        )
    
    def get_sources(self) -> List[str]:
        """Get list of all ingested source files."""
        return self._vector_store.list_sources()
    
    def get_collection_info(self) -> Dict:
        """Get information about the vector store collection."""
        return self._vector_store.get_collection_info()
    
    def clear_collection(self):
        """Clear all documents from the vector store."""
        self._vector_store.delete_collection()
        self._conversation_history.clear()
        print("🗑️ Collection cleared.")
    
    def clear_conversation(self):
        """Clear conversation history."""
        self._conversation_history.clear()
        print("🗑️ Conversation history cleared.")
    
    def get_conversation_history(self) -> List[Dict]:
        """Get conversation history as list of dicts."""
        return [
            {
                "role": turn.role,
                "content": turn.content,
                "timestamp": turn.timestamp,
                "sources": turn.sources if turn.role == "assistant" else [],
            }
            for turn in self._conversation_history
        ]
    
    def get_stats(self) -> Dict:
        """Get pipeline statistics."""
        return {
            "total_queries": self._total_queries,
            "total_documents_ingested": self._total_documents_ingested,
            "documents_in_store": self._vector_store.get_collection_info()["total_documents"],
            "sources": self.get_sources(),
            "conversation_turns": len(self._conversation_history),
            "embedding_model": self._embedder.model_name,
            "llm_model": self._llm.model_name,
        }
    
    def __repr__(self):
        info = self.get_collection_info()
        return (
            f"RAGPipeline(documents={info['total_documents']}, "
            f"queries={self._total_queries})"
        )