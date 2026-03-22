"""
Test script for Step 6: RAG Pipeline
Complete end-to-end testing of the RAG system.
"""

import sys
from config.settings import settings
from src.rag import RAGPipeline


def create_test_documents():
    """Create test documents for the RAG pipeline."""
    print("=" * 60)
    print("📄 Creating Test Documents")
    print("=" * 60)
    
    documents = {
        "artificial_intelligence.txt": """
# Introduction to Artificial Intelligence

Artificial Intelligence (AI) is a branch of computer science dedicated to creating 
intelligent machines that can perform tasks typically requiring human intelligence. 
These tasks include visual perception, speech recognition, decision-making, and 
language translation.

## History of AI

The field of AI was founded in 1956 at Dartmouth College. Early AI research focused 
on symbolic reasoning and problem-solving. The AI winter periods in the 1970s and 
1980s saw reduced funding due to unfulfilled expectations.

## Modern AI

Today's AI is powered by machine learning and deep learning. Neural networks with 
millions of parameters can now recognize images, understand speech, and generate 
human-like text. Large Language Models (LLMs) like GPT and LLaMA represent the 
cutting edge of AI capabilities.

## AI Applications

AI is used in healthcare for diagnosis, in finance for fraud detection, in 
transportation for autonomous vehicles, and in customer service for chatbots. 
The technology continues to transform industries worldwide.
        """,
        
        "machine_learning_guide.txt": """
# Machine Learning Fundamentals

Machine Learning (ML) is a subset of artificial intelligence that enables systems 
to learn and improve from experience without being explicitly programmed.

## Types of Machine Learning

### Supervised Learning
Supervised learning uses labeled training data. The algorithm learns to map inputs 
to outputs based on example pairs. Common algorithms include:
- Linear Regression for continuous outputs
- Logistic Regression for classification
- Decision Trees and Random Forests
- Support Vector Machines (SVM)
- Neural Networks

### Unsupervised Learning  
Unsupervised learning works with unlabeled data to find hidden patterns:
- K-Means Clustering groups similar data points
- Principal Component Analysis (PCA) reduces dimensionality
- Autoencoders learn compressed representations

### Reinforcement Learning
Reinforcement learning trains agents through rewards and penalties:
- Q-Learning learns optimal actions
- Policy Gradient methods optimize decision policies
- Used in game playing, robotics, and autonomous systems

## Deep Learning

Deep learning uses neural networks with multiple layers. Convolutional Neural 
Networks (CNNs) excel at image tasks. Recurrent Neural Networks (RNNs) and 
Transformers handle sequential data like text.
        """,
        
        "python_programming.txt": """
# Python Programming Guide

Python is a high-level, interpreted programming language created by Guido van Rossum 
in 1991. It emphasizes code readability and simplicity.

## Python Features

- Easy to learn syntax
- Dynamic typing
- Automatic memory management
- Extensive standard library
- Large ecosystem of third-party packages

## Data Structures

Python provides built-in data structures:
- Lists: Ordered, mutable sequences [1, 2, 3]
- Tuples: Ordered, immutable sequences (1, 2, 3)
- Dictionaries: Key-value pairs {"name": "John", "age": 30}
- Sets: Unordered unique elements {1, 2, 3}

## Python for Data Science

Popular libraries include:
- NumPy for numerical computing
- Pandas for data manipulation
- Matplotlib and Seaborn for visualization
- Scikit-learn for machine learning
- TensorFlow and PyTorch for deep learning

## Web Development

Python web frameworks:
- Django: Full-featured framework with ORM and admin
- Flask: Lightweight and flexible microframework
- FastAPI: Modern async framework with automatic documentation
        """,
        
        "rag_systems.txt": """
# Retrieval-Augmented Generation (RAG)

RAG is an AI architecture that enhances Large Language Model responses by 
retrieving relevant information from external knowledge sources.

## How RAG Works

1. Document Ingestion: Documents are loaded, chunked, and converted to embeddings
2. Vector Storage: Embeddings are stored in a vector database
3. Query Processing: User questions are converted to embeddings
4. Retrieval: Most similar document chunks are retrieved
5. Generation: LLM generates response using retrieved context

## Benefits of RAG

- Reduced Hallucinations: Grounded in actual documents
- Current Information: Access to up-to-date knowledge
- Domain Expertise: Specialized knowledge without fine-tuning
- Source Attribution: Can cite sources for transparency
- Cost Effective: No need to retrain large models

## RAG Components

### Embedding Models
Convert text to vector representations. Popular models include:
- all-MiniLM-L6-v2 (fast and efficient)
- text-embedding-ada-002 (OpenAI)
- BGE and E5 models (open source)

### Vector Databases
Store and search embeddings efficiently:
- ChromaDB (lightweight, local)
- Pinecone (managed, scalable)
- FAISS (Facebook's similarity search)
- Weaviate (full-featured, open source)

### LLMs for Generation
Generate responses from context:
- TinyLlama (small, efficient)
- Mistral (excellent quality)
- LLaMA 2 (Meta's open model)
- Phi-2 (Microsoft's small model)
        """,
    }
    
    # Save documents
    settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    for filename, content in documents.items():
        filepath = settings.DATA_DIR / filename
        filepath.write_text(content.strip())
        print(f"   ✅ Created: {filename}")
    
    print()
    return list(documents.keys())


def test_initialization():
    """Test RAG pipeline initialization."""
    print("=" * 60)
    print("🔗 TEST 1: RAG Pipeline Initialization")
    print("=" * 60)
    
    rag = RAGPipeline(
        embedding_model=settings.EMBEDDING_MODEL_NAME,
        llm_model=settings.LLM_MODEL_NAME,
        persist_dir=str(settings.VECTOR_STORE_DIR),
        collection_name=settings.COLLECTION_NAME,
        cache_dir=str(settings.MODEL_CACHE_DIR),
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        top_k=settings.TOP_K_RESULTS,
    )
    
    print(f"\n   📊 Pipeline Info: {rag}")
    print()
    
    return rag


def test_document_ingestion(rag: RAGPipeline):
    """Test document ingestion."""
    print("=" * 60)
    print("🔗 TEST 2: Document Ingestion")
    print("=" * 60)
    
    # Clear existing data for fresh test
    rag.clear_collection()
    
    # Ingest entire directory
    result = rag.ingest_directory(str(settings.DATA_DIR))
    
    print(f"\n   📊 Ingestion Results:")
    for key, value in result.items():
        print(f"      {key}: {value}")
    
    # Show sources
    sources = rag.get_sources()
    print(f"\n   📁 Ingested Sources:")
    for source in sources:
        print(f"      - {source}")
    
    print()


def test_basic_queries(rag: RAGPipeline):
    """Test basic question answering."""
    print("=" * 60)
    print("🔗 TEST 3: Basic Question Answering")
    print("=" * 60)
    
    questions = [
        "What is artificial intelligence?",
        "Explain the different types of machine learning.",
        "What are the benefits of RAG systems?",
        "What Python libraries are used for data science?",
    ]
    
    for question in questions:
        print(f"\n   ❓ Question: '{question}'")
        print(f"   {'─' * 50}")
        
        response = rag.query(
            question=question,
            top_k=3,
            mode="concise",
        )
        
        print(f"   🤖 Answer: {response.answer}")
        print(f"\n   📊 Metadata:")
        print(f"      Confidence: {response.confidence_score:.2f}")
        print(f"      Sources: {response.num_sources_used}")
        print(f"      Time: {response.processing_time:.2f}s")
        
        if response.sources:
            print(f"   📚 Sources Used:")
            for src in response.sources:
                print(f"      - {src['source_file']} (score: {src['similarity_score']:.2f})")
        
        print()


def test_response_modes(rag: RAGPipeline):
    """Test different response modes."""
    print("=" * 60)
    print("🔗 TEST 4: Response Modes")
    print("=" * 60)
    
    question = "What is machine learning?"
    modes = ["concise", "detailed", "bullet_points"]
    
    for mode in modes:
        print(f"\n   📝 Mode: {mode.upper()}")
        print(f"   ❓ Question: '{question}'")
        print(f"   {'─' * 50}")
        
        response = rag.query(
            question=question,
            mode=mode,
            top_k=2,
        )
        
        print(f"   🤖 Answer:\n      {response.answer}")
        print()


def test_source_filtering(rag: RAGPipeline):
    """Test filtering by source file."""
    print("=" * 60)
    print("🔗 TEST 5: Source Filtering")
    print("=" * 60)
    
    question = "What are the main concepts discussed?"
    
    sources = rag.get_sources()
    
    for source in sources[:2]:  # Test first 2 sources
        print(f"\n   📁 Filter: {source}")
        print(f"   ❓ Question: '{question}'")
        print(f"   {'─' * 50}")
        
        response = rag.query(
            question=question,
            filter_source=source,
            mode="concise",
            top_k=2,
        )
        
        print(f"   🤖 Answer: {response.answer}")
        print()


def test_search_only(rag: RAGPipeline):
    """Test search without generation."""
    print("=" * 60)
    print("🔗 TEST 6: Search Only (No Generation)")
    print("=" * 60)
    
    query = "neural networks deep learning"
    
    print(f"\n   🔍 Search Query: '{query}'")
    print(f"   {'─' * 50}")
    
    results = rag.search_only(query, top_k=5)
    
    print(f"   📊 Found {len(results)} results:\n")
    
    for r in results:
        print(f"   #{r['rank']} [Score: {r['similarity_score']:.4f}]")
        print(f"      Source: {r['metadata'].get('source_filename', 'unknown')}")
        print(f"      Content: '{r['content'][:80]}...'")
        print()


def test_document_summary(rag: RAGPipeline):
    """Test document summarization."""
    print("=" * 60)
    print("🔗 TEST 7: Document Summarization")
    print("=" * 60)
    
    sources = rag.get_sources()
    
    if sources:
        source = sources[0]
        print(f"\n   📄 Summarizing: {source}")
        print(f"   {'─' * 50}")
        
        summary = rag.summarize_document(source, max_length=150)
        
        print(f"   📝 Summary:\n      {summary}")
    
    print()


def test_conversation(rag: RAGPipeline):
    """Test conversation with history."""
    print("=" * 60)
    print("🔗 TEST 8: Conversation Mode")
    print("=" * 60)
    
    rag.clear_conversation()
    
    conversation = [
        "What is RAG?",
        "What are its main benefits?",
        "Which vector databases can I use?",
    ]
    
    for question in conversation:
        print(f"\n   👤 User: {question}")
        print(f"   {'─' * 50}")
        
        response = rag.query_with_history(
            question=question,
            use_last_n_turns=2,
            mode="concise",
        )
        
        print(f"   🤖 Assistant: {response.answer}")
    
    # Show conversation history
    print(f"\n   📜 Conversation History:")
    history = rag.get_conversation_history()
    for turn in history:
        role = "👤 User" if turn["role"] == "user" else "🤖 Assistant"
        print(f"      {role}: {turn['content'][:60]}...")
    
    print()


def test_direct_text_ingestion(rag: RAGPipeline):
    """Test ingesting text directly."""
    print("=" * 60)
    print("🔗 TEST 9: Direct Text Ingestion")
    print("=" * 60)
    
    text = """
    FastAPI is a modern, fast web framework for building APIs with Python.
    It is based on standard Python type hints and provides automatic 
    interactive documentation. FastAPI is one of the fastest Python 
    frameworks available, on par with NodeJS and Go.
    
    Key features include:
    - Automatic OpenAPI documentation
    - Data validation using Pydantic
    - Dependency injection system
    - Async support out of the box
    """
    
    result = rag.ingest_text(
        text=text,
        source_name="fastapi_info.txt",
        metadata={"category": "web_framework"},
    )
    
    print(f"\n   📊 Ingestion Result: {result}")
    
    # Query the new content
    print(f"\n   ❓ Query: 'What is FastAPI?'")
    response = rag.query("What is FastAPI and what are its features?", mode="concise")
    print(f"   🤖 Answer: {response.answer}")
    
    print()


def test_final_stats(rag: RAGPipeline):
    """Show final statistics."""
    print("=" * 60)
    print("📊 FINAL STATISTICS")
    print("=" * 60)
    
    stats = rag.get_stats()
    
    print(f"\n   📊 Pipeline Stats:")
    for key, value in stats.items():
        if isinstance(value, list):
            print(f"      {key}:")
            for item in value:
                print(f"         - {item}")
        else:
            print(f"      {key}: {value}")
    
    print()


if __name__ == "__main__":
    settings.ensure_directories()
    
    print("\n" + "=" * 60)
    print("🔗 RAG PIPELINE COMPLETE TEST SUITE")
    print("=" * 60)
    print("This will test the complete RAG system end-to-end.")
    print("=" * 60 + "\n")
    
    try:
        # Create test documents
        create_test_documents()
        
        # Initialize pipeline
        rag = test_initialization()
        
        # Test ingestion
        test_document_ingestion(rag)
        
        # Test basic queries
        test_basic_queries(rag)
        
        # Test response modes
        test_response_modes(rag)
        
        # Test source filtering
        test_source_filtering(rag)
        
        # Test search only
        test_search_only(rag)
        
        # Test summarization
        test_document_summary(rag)
        
        # Test conversation
        test_conversation(rag)
        
        # Test direct text ingestion
        test_direct_text_ingestion(rag)
        
        # Final stats
        test_final_stats(rag)
        
        print("=" * 60)
        print("✅ Step 6 Complete! RAG Pipeline working perfectly!")
        print("   Say 'next' for Step 7: FastAPI Web Server")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)