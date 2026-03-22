"""
FastAPI Routes Module
Defines all API endpoints for the Document Intelligence System.

Endpoints:
    - Health & Info
    - Document Management
    - Query & Search
    - Conversation
    - Summarization
"""

from typing import List, Optional
from fastapi import FastAPI, APIRouter, HTTPException, UploadFile, File, Form, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from pathlib import Path
import shutil
import time

# Will be initialized by create_app
rag_pipeline = None


# ════════════════════════════════════════════════════════════
# REQUEST/RESPONSE MODELS
# ════════════════════════════════════════════════════════════

class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    message: str = "Document Intelligence API is running"
    version: str = "1.0.0"


class QueryRequest(BaseModel):
    """Request model for querying the RAG system."""
    question: str = Field(..., min_length=1, description="The question to ask")
    top_k: Optional[int] = Field(3, ge=1, le=10, description="Number of sources to retrieve")
    mode: Optional[str] = Field("concise", description="Response mode: concise, detailed, bullet_points, eli5, technical")
    filter_source: Optional[str] = Field(None, description="Filter results to specific source file")
    include_sources: Optional[bool] = Field(True, description="Include source documents in response")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is machine learning?",
                "top_k": 3,
                "mode": "concise",
                "include_sources": True
            }
        }


class QueryResponse(BaseModel):
    """Response model for queries."""
    answer: str
    query: str
    sources: List[dict] = []
    confidence_score: float
    processing_time: float
    num_sources_used: int
    model_used: str


class SearchRequest(BaseModel):
    """Request model for semantic search."""
    query: str = Field(..., min_length=1, description="Search query")
    top_k: Optional[int] = Field(5, ge=1, le=20, description="Number of results")
    filter_source: Optional[str] = Field(None, description="Filter by source file")


class SearchResult(BaseModel):
    """Single search result."""
    rank: int
    chunk_id: str
    content: str
    source_file: str
    similarity_score: float


class SearchResponse(BaseModel):
    """Response model for search."""
    query: str
    results: List[SearchResult]
    total_results: int


class ChatMessage(BaseModel):
    """Single chat message."""
    role: str = Field(..., description="'user' or 'assistant'")
    content: str


class ChatRequest(BaseModel):
    """Request model for chat/conversation."""
    message: str = Field(..., min_length=1, description="User message")
    use_history: Optional[bool] = Field(True, description="Use conversation history")
    history_turns: Optional[int] = Field(3, ge=1, le=10, description="Number of history turns to use")
    mode: Optional[str] = Field("concise", description="Response mode")


class ChatResponse(BaseModel):
    """Response model for chat."""
    response: str
    sources: List[dict]
    confidence_score: float


class IngestTextRequest(BaseModel):
    """Request model for ingesting text."""
    text: str = Field(..., min_length=10, description="Text content to ingest")
    source_name: str = Field(..., min_length=1, description="Name for this content")
    metadata: Optional[dict] = Field(None, description="Additional metadata")


class SummarizeRequest(BaseModel):
    """Request model for summarization."""
    source_filename: str = Field(..., description="Name of the source file to summarize")
    max_length: Optional[int] = Field(200, ge=50, le=500, description="Maximum summary length in tokens")


class StatsResponse(BaseModel):
    """Response model for statistics."""
    total_queries: int
    total_documents_ingested: int
    documents_in_store: int
    sources: List[str]
    conversation_turns: int
    embedding_model: str
    llm_model: str


# ════════════════════════════════════════════════════════════
# API ROUTER
# ════════════════════════════════════════════════════════════

router = APIRouter()


# ── Health & Info ─────────────────────────────────────────

@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health Check",
)
async def health_check():
    """Check if the API is running and healthy."""
    return HealthResponse()


@router.get(
    "/stats",
    response_model=StatsResponse,
    tags=["Info"],
    summary="Get System Statistics",
)
async def get_stats():
    """Get statistics about the RAG system."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    stats = rag_pipeline.get_stats()
    return StatsResponse(**stats)


@router.get(
    "/sources",
    response_model=List[str],
    tags=["Info"],
    summary="List All Sources",
)
async def list_sources():
    """Get list of all ingested source documents."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    return rag_pipeline.get_sources()


# ── Document Management ───────────────────────────────────

@router.post(
    "/documents/upload",
    tags=["Documents"],
    summary="Upload Document",
)
async def upload_document(
    file: UploadFile = File(..., description="Document file (PDF, TXT, DOCX)"),
):
    """
    Upload and ingest a document into the RAG system.
    
    Supported formats: PDF, TXT, DOCX
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    # Validate file extension
    allowed_extensions = {".pdf", ".txt", ".docx"}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {allowed_extensions}"
        )
    
    try:
        # Save uploaded file
        from config.settings import settings
        upload_path = settings.DATA_DIR / file.filename
        
        with open(upload_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        
        # Ingest the document
        result = rag_pipeline.ingest_file(str(upload_path))
        
        return {
            "message": "Document uploaded and ingested successfully",
            "filename": file.filename,
            "details": result,
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/documents/ingest-text",
    tags=["Documents"],
    summary="Ingest Raw Text",
)
async def ingest_text(request: IngestTextRequest):
    """Ingest raw text directly into the RAG system."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        result = rag_pipeline.ingest_text(
            text=request.text,
            source_name=request.source_name,
            metadata=request.metadata,
        )
        return {
            "message": "Text ingested successfully",
            "details": result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/documents/ingest-directory",
    tags=["Documents"],
    summary="Ingest Directory",
)
async def ingest_directory(
    directory: str = Query(..., description="Path to directory containing documents")
):
    """Ingest all documents from a directory."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    dir_path = Path(directory)
    if not dir_path.exists() or not dir_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory not found: {directory}")
    
    try:
        result = rag_pipeline.ingest_directory(directory)
        return {
            "message": "Directory ingested successfully",
            "details": result,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/documents/{source_filename}",
    tags=["Documents"],
    summary="Delete Document",
)
async def delete_document(source_filename: str):
    """Delete all chunks from a specific source document."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        deleted = rag_pipeline._vector_store.delete_by_source(source_filename)
        return {
            "message": f"Deleted {deleted} chunks from '{source_filename}'",
            "chunks_deleted": deleted,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/documents",
    tags=["Documents"],
    summary="Clear All Documents",
)
async def clear_all_documents():
    """Delete all documents from the vector store."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        rag_pipeline.clear_collection()
        return {"message": "All documents cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Query & Search ────────────────────────────────────────

@router.post(
    "/query",
    response_model=QueryResponse,
    tags=["Query"],
    summary="Ask a Question",
)
async def query(request: QueryRequest):
    """
    Ask a question and get an AI-generated answer based on your documents.
    
    The system will:
    1. Search for relevant document chunks
    2. Use them as context for the LLM
    3. Generate a grounded answer with source attribution
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        response = rag_pipeline.query(
            question=request.question,
            top_k=request.top_k,
            mode=request.mode,
            filter_source=request.filter_source,
            include_sources=request.include_sources,
        )
        
        return QueryResponse(
            answer=response.answer,
            query=response.query,
            sources=response.sources,
            confidence_score=response.confidence_score,
            processing_time=response.processing_time,
            num_sources_used=response.num_sources_used,
            model_used=response.model_used,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/search",
    response_model=SearchResponse,
    tags=["Query"],
    summary="Semantic Search",
)
async def search(request: SearchRequest):
    """
    Perform semantic search across documents without LLM generation.
    
    Returns the most relevant document chunks for the query.
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        results = rag_pipeline.search_only(
            query=request.query,
            top_k=request.top_k,
            filter_source=request.filter_source,
        )
        
        formatted_results = [
            SearchResult(
                rank=r["rank"],
                chunk_id=r["chunk_id"],
                content=r["content"],
                source_file=r["metadata"].get("source_filename", "unknown"),
                similarity_score=r["similarity_score"],
            )
            for r in results
        ]
        
        return SearchResponse(
            query=request.query,
            results=formatted_results,
            total_results=len(formatted_results),
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── Chat/Conversation ─────────────────────────────────────

@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Chat with Documents",
)
async def chat(request: ChatRequest):
    """
    Have a conversation with your documents.
    
    Maintains conversation history for context-aware responses.
    """
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    try:
        if request.use_history:
            response = rag_pipeline.query_with_history(
                question=request.message,
                use_last_n_turns=request.history_turns,
                mode=request.mode,
            )
        else:
            response = rag_pipeline.query(
                question=request.message,
                mode=request.mode,
            )
        
        return ChatResponse(
            response=response.answer,
            sources=response.sources,
            confidence_score=response.confidence_score,
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/chat/history",
    tags=["Chat"],
    summary="Get Conversation History",
)
async def get_chat_history():
    """Get the current conversation history."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    return {
        "history": rag_pipeline.get_conversation_history(),
        "total_turns": len(rag_pipeline._conversation_history),
    }


@router.delete(
    "/chat/history",
    tags=["Chat"],
    summary="Clear Conversation History",
)
async def clear_chat_history():
    """Clear the conversation history."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    rag_pipeline.clear_conversation()
    return {"message": "Conversation history cleared"}


# ── Summarization ─────────────────────────────────────────

@router.post(
    "/summarize",
    tags=["Summarize"],
    summary="Summarize Document",
)
async def summarize(request: SummarizeRequest):
    """Generate a summary of a specific document."""
    if rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")
    
    # Check if source exists
    sources = rag_pipeline.get_sources()
    if request.source_filename not in sources:
        raise HTTPException(
            status_code=404,
            detail=f"Source '{request.source_filename}' not found. Available: {sources}"
        )
    
    try:
        summary = rag_pipeline.summarize_document(
            source_filename=request.source_filename,
            max_length=request.max_length,
        )
        
        return {
            "source": request.source_filename,
            "summary": summary,
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ════════════════════════════════════════════════════════════
# APP FACTORY
# ════════════════════════════════════════════════════════════

def create_app(
    title: str = "Document Intelligence API",
    version: str = "1.0.0",
    description: str = None,
    rag_instance=None,
) -> FastAPI:
    """
    Create and configure the FastAPI application.
    
    Args:
        title: API title.
        version: API version.
        description: API description.
        rag_instance: Initialized RAGPipeline instance.
        
    Returns:
        Configured FastAPI application.
    """
    global rag_pipeline
    rag_pipeline = rag_instance
    
    if description is None:
        description = """
# 🔗 Document Intelligence API

AI-powered document analysis and question-answering system using RAG (Retrieval-Augmented Generation).

## Features

- 📄 **Document Ingestion**: Upload PDF, TXT, DOCX files
- 🔍 **Semantic Search**: Find relevant content using AI
- ❓ **Question Answering**: Get AI-generated answers from your documents
- 💬 **Conversation Mode**: Multi-turn conversations with context
- 📝 **Summarization**: Auto-generate document summaries

## How It Works

1. **Upload Documents**: Ingest your documents into the system
2. **Ask Questions**: Query your documents in natural language
3. **Get Answers**: Receive AI-generated responses with source citations

## Tech Stack

- 🦙 TinyLlama LLM (runs locally)
- 🧠 Sentence Transformers (embeddings)
- 🗄️ ChromaDB (vector database)
- ⚡ FastAPI (web framework)
        """
    
    app = FastAPI(
        title=title,
        version=version,
        description=description,
        docs_url="/docs",
        redoc_url="/redoc",
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include router
    app.include_router(router, prefix="/api/v1")
    
    # Root endpoint
    @app.get("/", tags=["Root"])
    async def root():
        return {
            "message": "Welcome to Document Intelligence API",
            "docs": "/docs",
            "health": "/api/v1/health",
        }
    
    return app