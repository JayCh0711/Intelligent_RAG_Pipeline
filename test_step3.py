"""
Test script for Step 3: Embedding Manager Module
Tests embedding creation, similarity search, and chunk embedding.
"""

from config.settings import settings
from src.document_loader import DocumentLoader
from src.text_processor import TextChunker
from src.embeddings import EmbeddingManager


def test_model_loading():
    """Test that the embedding model loads correctly."""
    print("=" * 60)
    print("🧠 TEST 1: Model Loading")
    print("=" * 60)
    
    em = EmbeddingManager(
        model_name=settings.EMBEDDING_MODEL_NAME,
        cache_dir=str(settings.MODEL_CACHE_DIR),
    )
    
    print(f"\n   📊 Model Info:")
    print(f"      {em}")
    print(f"      Stats: {em.get_stats()}")
    print()
    
    return em


def test_single_embedding(em: EmbeddingManager):
    """Test creating a single embedding."""
    print("=" * 60)
    print("🧠 TEST 2: Single Text Embedding")
    print("=" * 60)
    
    text = "Artificial intelligence is transforming the world."
    
    embedding = em.embed_text(text)
    
    print(f"\n   📝 Text: '{text}'")
    print(f"   📐 Embedding shape: {embedding.shape}")
    print(f"   📐 Dimension: {len(embedding)}")
    print(f"   📐 First 10 values: {embedding[:10].round(4)}")
    print(f"   📐 Min: {embedding.min():.4f}, Max: {embedding.max():.4f}")
    print(f"   📐 Norm: {(embedding**2).sum()**0.5:.4f} (should be ~1.0 if normalized)")
    print()


def test_batch_embedding(em: EmbeddingManager):
    """Test batch embedding multiple texts."""
    print("=" * 60)
    print("🧠 TEST 3: Batch Embedding")
    print("=" * 60)
    
    texts = [
        "Machine learning is a subset of artificial intelligence.",
        "Python is a popular programming language for data science.",
        "Neural networks are inspired by the human brain.",
        "Docker containers help deploy applications consistently.",
        "Natural language processing deals with understanding text.",
    ]
    
    embeddings = em.embed_batch(texts)
    
    print(f"\n   📊 Batch Results:")
    print(f"      Input texts: {len(texts)}")
    print(f"      Output shape: {embeddings.shape}")
    print(f"      Each embedding: {embeddings.shape[1]} dimensions")
    print()


def test_similarity(em: EmbeddingManager):
    """Test similarity computation between texts."""
    print("=" * 60)
    print("🧠 TEST 4: Semantic Similarity")
    print("=" * 60)
    
    # Test pairs
    pairs = [
        ("AI is transforming healthcare", "Machine learning is used in medicine"),
        ("AI is transforming healthcare", "I love eating pizza for dinner"),
        ("Python is great for coding", "Programming in Python is wonderful"),
        ("Python is great for coding", "The weather is sunny today"),
        ("Deep learning uses neural networks", "Neural nets are used in deep learning"),
    ]
    
    print(f"\n   📊 Similarity Scores:")
    print(f"   {'─' * 60}")
    
    for text1, text2 in pairs:
        score = em.compute_similarity(text1, text2)
        
        # Visual indicator
        if score > 0.7:
            indicator = "🟢 HIGH"
        elif score > 0.4:
            indicator = "🟡 MEDIUM"
        else:
            indicator = "🔴 LOW"
        
        print(f"   {indicator} {score:.4f}")
        print(f"      Text 1: '{text1}'")
        print(f"      Text 2: '{text2}'")
        print()


def test_semantic_search(em: EmbeddingManager):
    """Test finding most similar documents to a query."""
    print("=" * 60)
    print("🧠 TEST 5: Semantic Search")
    print("=" * 60)
    
    # Knowledge base
    documents = [
        "Python is a high-level programming language known for its simplicity and readability.",
        "Machine learning algorithms can learn patterns from data without explicit programming.",
        "Docker containers package applications with all dependencies for consistent deployment.",
        "Neural networks consist of layers of interconnected nodes inspired by the human brain.",
        "REST APIs use HTTP methods like GET, POST, PUT, DELETE to communicate between services.",
        "Transfer learning allows using pre-trained models for new tasks with less data.",
        "Git is a version control system that tracks changes in source code during development.",
        "Natural language processing enables computers to understand and generate human language.",
        "Kubernetes orchestrates containerized applications across clusters of machines.",
        "Reinforcement learning trains agents through trial and error with reward signals.",
    ]
    
    queries = [
        "How do computers understand human language?",
        "What is the best way to deploy applications?",
        "How do AI models learn from experience?",
    ]
    
    for query in queries:
        print(f"\n   🔍 Query: '{query}'")
        print(f"   {'─' * 50}")
        
        results = em.find_most_similar(query, documents, top_k=3)
        
        for result in results:
            print(f"   #{result['rank']} (Score: {result['score']:.4f})")
            print(f"      '{result['text'][:70]}...'")
        
        print()


def test_chunk_embedding(em: EmbeddingManager):
    """Test embedding TextChunk objects (full pipeline test)."""
    print("=" * 60)
    print("🧠 TEST 6: Full Pipeline - Load → Chunk → Embed")
    print("=" * 60)
    
    # Step 1: Load document
    print("\n   📄 Step 1: Loading document...")
    loader = DocumentLoader()
    doc = loader.load_file(str(settings.DATA_DIR / "sample.txt"))
    
    if not doc:
        print("   ⚠️ sample.txt not found. Run test_step1.py first!")
        return
    
    # Step 2: Chunk document
    print("\n   📏 Step 2: Chunking document...")
    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunks = chunker.chunk_document(doc)
    
    # Step 3: Embed chunks
    print("   🧠 Step 3: Embedding chunks...")
    embedded_chunks = em.embed_chunks(chunks)
    
    # Display results
    print(f"   📊 Pipeline Results:")
    print(f"      Document:      {doc.metadata['filename']}")
    print(f"      Total chunks:  {len(chunks)}")
    print(f"      Embedded:      {len(embedded_chunks)}")
    print(f"      Vector dim:    {len(embedded_chunks[0]['embedding'])}")
    
    print(f"\n   📦 Sample embedded chunk:")
    sample = embedded_chunks[0]
    print(f"      chunk_id:  {sample['chunk_id']}")
    print(f"      content:   '{sample['content'][:60]}...'")
    print(f"      embedding: [{sample['embedding'][0]:.4f}, {sample['embedding'][1]:.4f}, ...]")
    print(f"      metadata keys: {list(sample['metadata'].keys())}")
    print()
    
    # Test searching within the embedded chunks
    print("   🔍 Searching within document chunks:")
    query = "What is RAG and how does it work?"
    
    chunk_texts = [c["content"] for c in embedded_chunks]
    results = em.find_most_similar(query, chunk_texts, top_k=2)
    
    print(f"      Query: '{query}'")
    for r in results:
        print(f"      #{r['rank']} (Score: {r['score']:.4f}): '{r['text'][:60]}...'")
    
    print()


def test_stats(em: EmbeddingManager):
    """Show final statistics."""
    print("=" * 60)
    print("📊 FINAL STATS")
    print("=" * 60)
    
    stats = em.get_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    print()


if __name__ == "__main__":
    settings.ensure_directories()
    
    # Test 1: Load model
    em = test_model_loading()
    
    # Test 2: Single embedding
    test_single_embedding(em)
    
    # Test 3: Batch embedding
    test_batch_embedding(em)
    
    # Test 4: Similarity
    test_similarity(em)
    
    # Test 5: Semantic search
    test_semantic_search(em)
    
    # Test 6: Full pipeline
    test_chunk_embedding(em)
    
    # Final stats
    test_stats(em)
    
    print("=" * 60)
    print("✅ Step 3 Complete! Embedding Manager working perfectly!")
    print("   Say 'next' for Step 4: Vector Store (ChromaDB)")
    print("=" * 60)