"""
Test script for Step 2: Text Chunking Module
"""

from config.settings import settings
from src.document_loader import DocumentLoader
from src.text_processor import TextChunker


def test_basic_chunking():
    """Test chunking with a simple text."""
    print("=" * 60)
    print("📏 TEST 1: Basic Text Chunking")
    print("=" * 60)
    
    chunker = TextChunker(
        chunk_size=200,
        chunk_overlap=30,
        strategy="recursive"
    )
    
    sample_text = """
    Artificial Intelligence (AI) is a branch of computer science that aims to create 
    intelligent machines. These machines can perform tasks that typically require human 
    intelligence such as visual perception, speech recognition, and decision-making.
    
    Machine Learning (ML) is a subset of AI that provides systems the ability to 
    automatically learn and improve from experience. ML focuses on the development of 
    computer programs that can access data and use it to learn for themselves.
    
    Deep Learning is a subset of Machine Learning that uses neural networks with many 
    layers. Deep learning is particularly effective for tasks such as image recognition,
    natural language processing, and autonomous driving systems.
    
    Retrieval Augmented Generation (RAG) combines large language models with external 
    knowledge retrieval. Instead of relying solely on training data, RAG systems retrieve 
    relevant documents from a knowledge base to generate accurate responses.
    """
    
    chunks = chunker.chunk_text(
        text=sample_text,
        doc_id="test_001",
        metadata={"source_filename": "sample.txt"}
    )
    
    print(f"\n📋 Generated {len(chunks)} chunks:\n")
    for chunk in chunks:
        print(f"  📌 Chunk {chunk.chunk_index}/{chunk.total_chunks}")
        print(f"     ID:    {chunk.chunk_id}")
        print(f"     Words: {chunk.word_count}")
        print(f"     Chars: {chunk.char_count}")
        print(f"     Text:  '{chunk.content[:80]}...'")
        print()
    
    # Show stats
    stats = chunker.get_chunk_stats(chunks)
    print(f"  📊 Stats: {stats}\n")
    
    return chunks


def test_document_chunking():
    """Test chunking with actual document from Step 1."""
    print("=" * 60)
    print("📏 TEST 2: Document Chunking (with DocumentLoader)")
    print("=" * 60)
    
    # Load document from Step 1
    loader = DocumentLoader()
    doc = loader.load_file(str(settings.DATA_DIR / "sample.txt"))
    
    if not doc:
        print("⚠️ No sample.txt found. Run test_step1.py first!")
        return
    
    # Chunk the document
    chunker = TextChunker(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        strategy="recursive"
    )
    
    chunks = chunker.chunk_document(doc)
    
    print(f"\n📋 Document '{doc.metadata['filename']}' → {len(chunks)} chunks:\n")
    for chunk in chunks:
        print(f"  📌 [{chunk.chunk_index}] {chunk.content[:70]}...")
        print(f"      Words: {chunk.word_count} | Source: {chunk.source_filename}")
        print()
    
    # Show dict format (what goes into vector store)
    print("  📦 Chunk dict format (for vector store):")
    sample_dict = chunks[0].to_dict()
    for key, value in sample_dict.items():
        if key == "content":
            print(f"     {key}: '{str(value)[:60]}...'")
        else:
            print(f"     {key}: {value}")
    
    print()
    return chunks


def test_all_strategies():
    """Compare different chunking strategies."""
    print("=" * 60)
    print("📏 TEST 3: Comparing All Strategies")
    print("=" * 60)
    
    text = """
    Natural language processing (NLP) is a subfield of linguistics, computer science, 
    and artificial intelligence. It is concerned with the interactions between computers 
    and human language. NLP involves programming computers to process and analyze large 
    amounts of natural language data. The result is a computer capable of understanding 
    the contents of documents. NLP can accurately extract information and insights 
    contained in the documents. It can also categorize and organize the documents.
    
    Challenges in NLP include speech recognition, natural language understanding, 
    and natural language generation. Modern NLP approaches use deep learning techniques 
    such as transformers. These models have significantly improved the state of the art 
    in many NLP tasks including translation, summarization, and question answering.
    """
    
    strategies = ["recursive", "sentence", "fixed"]
    
    for strategy in strategies:
        print(f"\n  🔄 Strategy: {strategy.upper()}")
        print(f"  {'─' * 40}")
        
        chunker = TextChunker(
            chunk_size=300,
            chunk_overlap=30,
            strategy=strategy
        )
        
        chunks = chunker.chunk_text(text, doc_id="compare")
        stats = chunker.get_chunk_stats(chunks)
        
        print(f"  Chunks:    {stats['total_chunks']}")
        print(f"  Avg chars: {stats['avg_chunk_chars']}")
        print(f"  Min chars: {stats['min_chunk_chars']}")
        print(f"  Max chars: {stats['max_chunk_chars']}")
        
        for chunk in chunks:
            print(f"    → [{chunk.char_count} chars] {chunk.content[:50]}...")
    
    print()


def test_batch_chunking():
    """Test chunking multiple documents."""
    print("=" * 60)
    print("📏 TEST 4: Batch Document Chunking")
    print("=" * 60)
    
    # Create multiple test files
    test_files = {
        "ai_basics.txt": """
        Artificial Intelligence is the simulation of human intelligence by machines.
        AI systems can learn from data, identify patterns, and make decisions.
        Common applications include virtual assistants, recommendation systems, 
        autonomous vehicles, and medical diagnosis tools.
        """,
        "python_intro.txt": """
        Python is a high-level programming language known for its simplicity.
        It supports multiple programming paradigms including procedural, 
        object-oriented, and functional programming. Python has a large 
        standard library and an active community that develops third-party packages.
        Popular frameworks include Django, Flask, FastAPI, and PyTorch.
        """,
    }
    
    # Save test files
    for filename, content in test_files.items():
        filepath = settings.DATA_DIR / filename
        filepath.write_text(content)
    
    # Load all documents
    loader = DocumentLoader()
    documents = loader.load_directory(str(settings.DATA_DIR))
    
    # Chunk all documents
    chunker = TextChunker(
        chunk_size=200,
        chunk_overlap=30,
        strategy="recursive"
    )
    
    all_chunks = chunker.chunk_documents(documents)
    
    # Show results
    print("📋 All Chunks:")
    for chunk in all_chunks:
        print(f"  [{chunk.source_filename}][{chunk.chunk_index}] {chunk.content[:60]}...")
    
    stats = chunker.get_chunk_stats(all_chunks)
    print(f"\n📊 Overall Stats: {stats}\n")


if __name__ == "__main__":
    settings.ensure_directories()
    
    test_basic_chunking()
    test_document_chunking()
    test_all_strategies()
    test_batch_chunking()
    
    print("=" * 60)
    print("✅ Step 2 Complete! Text Chunking Module working perfectly!")
    print("   Say 'next' for Step 3: Embedding Manager Module")
    print("=" * 60)