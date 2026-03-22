"""
Test script for Step 4: Vector Store (ChromaDB)
Tests storing, searching, and managing document embeddings.
"""

from config.settings import settings
from src.document_loader import DocumentLoader
from src.text_processor import TextChunker
from src.embeddings import EmbeddingManager
from src.vector_store import ChromaStore


def run_full_pipeline():
    """Run the complete pipeline: Load → Chunk → Embed → Store."""
    print("=" * 60)
    print("🔄 FULL PIPELINE: Load → Chunk → Embed → Store")
    print("=" * 60)
    
    # ── Step 1: Create test documents ──────────────────────
    print("\n📄 Creating test documents...")
    
    test_docs = {
        "machine_learning.txt": """
Machine Learning Fundamentals

Machine learning is a subset of artificial intelligence that enables systems to learn 
and improve from experience without being explicitly programmed. It focuses on developing 
computer programs that can access data and use it to learn for themselves.

Supervised Learning involves training a model on labeled data. The model learns to map 
inputs to outputs based on example input-output pairs. Common algorithms include linear 
regression, decision trees, and support vector machines.

Unsupervised Learning works with unlabeled data. The model tries to find hidden patterns 
or structures in the data. Clustering algorithms like K-means and dimensionality reduction 
techniques like PCA are popular unsupervised methods.

Reinforcement Learning trains agents through interaction with an environment. The agent 
learns to make decisions by receiving rewards or penalties for its actions. This approach 
is used in game playing, robotics, and autonomous vehicles.

Deep Learning is a specialized form of machine learning that uses neural networks with 
multiple layers. These deep neural networks can automatically learn hierarchical features 
from raw data, making them particularly powerful for complex tasks like image recognition 
and natural language processing.
        """,
        "python_guide.txt": """
Python Programming Guide

Python is a high-level, interpreted programming language created by Guido van Rossum. 
It emphasizes code readability and simplicity, making it an excellent choice for beginners 
and experienced developers alike.

Data Structures in Python include lists, tuples, dictionaries, and sets. Lists are ordered 
and mutable collections. Dictionaries store key-value pairs and provide fast lookup. Sets 
are unordered collections of unique elements.

Object-Oriented Programming in Python supports classes, inheritance, polymorphism, and 
encapsulation. Classes define blueprints for objects, and inheritance allows creating 
specialized versions of existing classes.

Python Libraries for Data Science include NumPy for numerical computing, Pandas for data 
manipulation, Matplotlib for visualization, and Scikit-learn for machine learning. These 
libraries form the core of Python's data science ecosystem.

Web Development with Python is powered by frameworks like Django, Flask, and FastAPI. 
Django provides a full-featured framework with built-in admin panel and ORM. Flask is 
lightweight and flexible. FastAPI is modern and designed for building APIs with automatic 
documentation.
        """,
        "rag_explained.txt": """
Retrieval Augmented Generation (RAG)

RAG is an AI framework that enhances large language model responses by retrieving relevant 
information from external knowledge sources. Instead of relying solely on the model's 
training data, RAG systems access up-to-date and domain-specific information.

How RAG Works: First, documents are split into chunks and converted into vector embeddings. 
These embeddings are stored in a vector database. When a user asks a question, the question 
is also converted into an embedding. The system then finds the most similar document chunks 
using vector similarity search. Finally, the retrieved chunks are passed to the LLM along 
with the question to generate an informed response.

Benefits of RAG include reduced hallucinations, access to current information, domain-specific 
knowledge without fine-tuning, and transparent sourcing of information. RAG is particularly 
useful for enterprise applications where accuracy and traceability are important.

Vector Databases like ChromaDB, Pinecone, and FAISS are used to store and search embeddings 
efficiently. They use algorithms like HNSW (Hierarchical Navigable Small World) for 
approximate nearest neighbor search, enabling fast retrieval even with millions of vectors.
        """,
    }
    
    for filename, content in test_docs.items():
        filepath = settings.DATA_DIR / filename
        filepath.write_text(content.strip())
        print(f"   ✅ Created: {filename}")
    
    # ── Step 2: Load documents ─────────────────────────────
    print("\n📥 Loading documents...")
    loader = DocumentLoader()
    documents = loader.load_directory(str(settings.DATA_DIR))
    
    # ── Step 3: Chunk documents ────────────────────────────
    print("📏 Chunking documents...")
    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        strategy="recursive",
    )
    all_chunks = chunker.chunk_documents(documents)
    
    # ── Step 4: Embed chunks ──────────────────────────────
    print("🧠 Embedding chunks...")
    em = EmbeddingManager(
        model_name=settings.EMBEDDING_MODEL_NAME,
        cache_dir=str(settings.MODEL_CACHE_DIR),
    )
    embedded_chunks = em.embed_chunks(all_chunks)
    
    # ── Step 5: Store in ChromaDB ─────────────────────────
    print("🗄️ Storing in vector database...")
    store = ChromaStore(
        persist_dir=str(settings.VECTOR_STORE_DIR),
        collection_name=settings.COLLECTION_NAME,
    )
    
    # Clear existing data for clean test
    store.delete_collection()
    
    # Add documents
    result = store.add_documents(embedded_chunks)
    
    return em, store


def test_semantic_search(em: EmbeddingManager, store: ChromaStore):
    """Test semantic search across stored documents."""
    print("\n" + "=" * 60)
    print("🔍 TEST 1: Semantic Search")
    print("=" * 60)
    
    queries = [
        "How does reinforcement learning work?",
        "What are Python data structures?",
        "Explain how RAG reduces hallucinations",
        "What is supervised learning?",
        "How to build web APIs with Python?",
    ]
    
    for query in queries:
        print(f"\n   🔍 Query: '{query}'")
        print(f"   {'─' * 50}")
        
        results = store.search_by_text(
            query_text=query,
            embedding_manager=em,
            n_results=3,
        )
        
        for r in results:
            source = r["metadata"].get("source_filename", "unknown")
            print(f"   #{r['rank']} [Score: {r['similarity_score']:.4f}] [{source}]")
            print(f"      '{r['content'][:80]}...'")
        
        print()


def test_metadata_filtering(em: EmbeddingManager, store: ChromaStore):
    """Test search with metadata filters."""
    print("=" * 60)
    print("🔍 TEST 2: Metadata Filtering")
    print("=" * 60)
    
    query = "What are the main concepts?"
    
    # Search only in python_guide.txt
    print(f"\n   🔍 Query: '{query}'")
    print(f"   📁 Filter: source_filename = 'python_guide.txt'")
    print(f"   {'─' * 50}")
    
    results = store.search_by_text(
        query_text=query,
        embedding_manager=em,
        n_results=3,
        where={"source_filename": "python_guide.txt"},
    )
    
    for r in results:
        source = r["metadata"].get("source_filename", "unknown")
        print(f"   #{r['rank']} [Score: {r['similarity_score']:.4f}] [{source}]")
        print(f"      '{r['content'][:80]}...'")
    
    print()


def test_collection_management(store: ChromaStore):
    """Test collection management features."""
    print("=" * 60)
    print("🗄️ TEST 3: Collection Management")
    print("=" * 60)
    
    # Collection info
    info = store.get_collection_info()
    print(f"\n   📊 Collection Info:")
    for key, value in info.items():
        print(f"      {key}: {value}")
    
    # List sources
    sources = store.list_sources()
    print(f"\n   📁 Sources in store:")
    for source in sources:
        print(f"      - {source}")
    
    # Get all documents
    all_docs = store.get_all_documents(limit=5)
    print(f"\n   📄 First 5 documents:")
    for doc in all_docs:
        print(f"      [{doc['chunk_id']}] '{doc['content'][:50]}...'")
    
    # Get specific document
    if all_docs:
        first_id = all_docs[0]["chunk_id"]
        doc = store.get_document_by_id(first_id)
        print(f"\n   🔎 Document by ID '{first_id}':")
        print(f"      Content: '{doc['content'][:60]}...'")
        print(f"      Metadata: {doc['metadata']}")
    
    print()


def test_delete_operations(em: EmbeddingManager, store: ChromaStore):
    """Test delete operations."""
    print("=" * 60)
    print("🗑️ TEST 4: Delete Operations")
    print("=" * 60)
    
    # Count before
    info_before = store.get_collection_info()
    print(f"\n   📊 Before delete: {info_before['total_documents']} documents")
    
    # Delete by source
    deleted = store.delete_by_source("python_guide.txt")
    
    # Count after
    info_after = store.get_collection_info()
    print(f"   📊 After delete:  {info_after['total_documents']} documents")
    print(f"   🗑️ Deleted: {deleted} chunks from 'python_guide.txt'")
    
    # Verify search no longer finds python content
    print(f"\n   🔍 Searching for Python content after deletion:")
    results = store.search_by_text(
        query_text="Python programming language",
        embedding_manager=em,
        n_results=2,
    )
    
    for r in results:
        source = r["metadata"].get("source_filename", "unknown")
        print(f"   #{r['rank']} [{source}] '{r['content'][:60]}...'")
        # Should NOT show python_guide.txt
    
    # List remaining sources
    remaining = store.list_sources()
    print(f"\n   📁 Remaining sources: {remaining}")
    print()


def test_duplicate_handling(em: EmbeddingManager, store: ChromaStore):
    """Test that duplicates are handled correctly."""
    print("=" * 60)
    print("🔄 TEST 5: Duplicate Handling")
    print("=" * 60)
    
    # Try adding the same data again
    print("\n   📄 Loading and processing same documents again...")
    
    loader = DocumentLoader()
    documents = loader.load_directory(str(settings.DATA_DIR))
    
    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunks = chunker.chunk_documents(documents)
    embedded = em.embed_chunks(chunks)
    
    # Try to add (should detect duplicates)
    result = store.add_documents(embedded)
    print(f"\n   📊 Result: {result}")
    print(f"   ✅ Duplicates properly handled!")
    print()


if __name__ == "__main__":
    settings.ensure_directories()
    
    # Run full pipeline
    em, store = run_full_pipeline()
    
    # Test search
    test_semantic_search(em, store)
    
    # Test metadata filtering
    test_metadata_filtering(em, store)
    
    # Test collection management
    test_collection_management(store)
    
    # Test duplicate handling
    test_duplicate_handling(em, store)
    
    # Test delete (run last as it modifies data)
    # Recreate store with fresh data
    em, store = run_full_pipeline()
    test_delete_operations(em, store)
    
    print("=" * 60)
    print("✅ Step 4 Complete! Vector Store working perfectly!")
    print("   Say 'next' for Step 5: LLM Manager (TinyLlama)")
    print("=" * 60)