"""
Document Intelligence System - Main Entry Point

Usage:
    python main.py                    # Start API server
    python main.py --ingest ./docs    # Ingest documents and start server
    python main.py --help             # Show help

API Documentation:
    http://localhost:8000/docs
"""

import argparse
import uvicorn
from pathlib import Path

from config.settings import settings
from src.rag import RAGPipeline
from src.api import create_app


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Document Intelligence System - AI-powered document analysis",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py                           Start API server
    python main.py --ingest ./documents      Ingest documents first, then start
    python main.py --port 8080               Use custom port
    python main.py --host 0.0.0.0            Allow external connections
        """
    )
    
    parser.add_argument(
        "--ingest",
        type=str,
        help="Directory to ingest documents from before starting server",
    )
    
    parser.add_argument(
        "--host",
        type=str,
        default=settings.API_HOST,
        help=f"Host to bind to (default: {settings.API_HOST})",
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=settings.API_PORT,
        help=f"Port to bind to (default: {settings.API_PORT})",
    )
    
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload (development mode)",
    )
    
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing vector store before starting",
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    print("\n" + "=" * 60)
    print("🚀 DOCUMENT INTELLIGENCE SYSTEM")
    print("=" * 60)
    
    # Ensure directories exist
    settings.ensure_directories()
    
    # Initialize RAG Pipeline
    print("\n📦 Initializing RAG Pipeline...")
    
    rag = RAGPipeline(
        embedding_model=settings.EMBEDDING_MODEL_NAME,
        llm_model=settings.LLM_MODEL_NAME,
        persist_dir=str(settings.VECTOR_STORE_DIR),
        collection_name=settings.COLLECTION_NAME,
        cache_dir=str(settings.MODEL_CACHE_DIR),
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        top_k=settings.TOP_K_RESULTS,
        max_new_tokens=settings.MAX_NEW_TOKENS,
        temperature=settings.TEMPERATURE,
    )
    
    # Clear if requested
    if args.clear:
        print("\n🗑️ Clearing existing vector store...")
        rag.clear_collection()
    
    # Ingest documents if path provided
    if args.ingest:
        ingest_path = Path(args.ingest)
        if ingest_path.exists():
            print(f"\n📁 Ingesting documents from: {ingest_path}")
            result = rag.ingest_directory(str(ingest_path))
            print(f"   ✅ Ingested {result.get('documents_processed', 0)} documents")
        else:
            print(f"⚠️ Directory not found: {ingest_path}")
    
    # Create FastAPI app
    app = create_app(
        title=settings.API_TITLE,
        version=settings.API_VERSION,
        rag_instance=rag,
    )
    
    # Print startup info
    print("\n" + "=" * 60)
    print("🌐 STARTING API SERVER")
    print("=" * 60)
    print(f"   Host:        {args.host}")
    print(f"   Port:        {args.port}")
    print(f"   Docs:        http://{args.host}:{args.port}/docs")
    print(f"   ReDoc:       http://{args.host}:{args.port}/redoc")
    print(f"   Health:      http://{args.host}:{args.port}/api/v1/health")
    print("=" * 60)
    print("\n📚 Press Ctrl+C to stop the server\n")
    
    # Start server
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()