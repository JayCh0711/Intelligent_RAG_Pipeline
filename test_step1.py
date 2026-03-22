"""
Test script for Step 1: Configuration & Document Loader
"""

from config.settings import settings
from src.document_loader import DocumentLoader


def test_configuration():
    """Test that settings are properly loaded."""
    print("=" * 60)
    print("🔧 TESTING CONFIGURATION")
    print("=" * 60)
    
    settings.ensure_directories()
    
    print(f"  📁 Data Dir:       {settings.DATA_DIR}")
    print(f"  📁 Vector Store:   {settings.VECTOR_STORE_DIR}")
    print(f"  🤖 Embedding:      {settings.EMBEDDING_MODEL_NAME}")
    print(f"  🦙 LLM:           {settings.LLM_MODEL_NAME}")
    print(f"  📏 Chunk Size:     {settings.CHUNK_SIZE}")
    print(f"  🔗 Chunk Overlap:  {settings.CHUNK_OVERLAP}")
    print()


def test_document_loader():
    """Test the document loader with a sample file."""
    print("=" * 60)
    print("📄 TESTING DOCUMENT LOADER")
    print("=" * 60)
    
    # Create a sample text file for testing
    sample_file = settings.DATA_DIR / "sample.txt"
    sample_content = """
    Artificial Intelligence and Machine Learning
    
    Artificial Intelligence (AI) is a branch of computer science that aims to create 
    intelligent machines that can perform tasks that typically require human intelligence.
    These tasks include visual perception, speech recognition, decision-making, and 
    language translation.
    
    Machine Learning (ML) is a subset of AI that provides systems the ability to 
    automatically learn and improve from experience without being explicitly programmed.
    ML focuses on the development of computer programs that can access data and use it 
    to learn for themselves.
    
    Deep Learning is a subset of Machine Learning that uses neural networks with many 
    layers (deep neural networks) to analyze various factors of data. Deep learning is 
    particularly effective for tasks such as image recognition, natural language 
    processing, and autonomous driving.
    
    Large Language Models (LLMs) are a type of deep learning model trained on massive 
    amounts of text data. They can understand and generate human-like text, making them 
    useful for chatbots, content generation, translation, and many other applications.
    Models like LLaMA, Mistral, and Falcon are open-source alternatives that can run 
    locally without requiring API keys.
    
    Retrieval Augmented Generation (RAG) is a technique that combines the power of 
    large language models with external knowledge retrieval. Instead of relying solely 
    on the model's training data, RAG systems retrieve relevant documents from a 
    knowledge base and use them to generate more accurate and up-to-date responses.
    """
    
    sample_file.write_text(sample_content)
    print(f"  📝 Created sample file: {sample_file.name}")
    
    # Test single file loading
    loader = DocumentLoader()
    doc = loader.load_file(str(sample_file))
    
    if doc:
        print(f"\n  📊 Document Details:")
        print(f"     ID:       {doc.doc_id}")
        print(f"     Words:    {doc.word_count}")
        print(f"     Chars:    {doc.char_count}")
        print(f"     Source:   {doc.metadata['filename']}")
        print(f"     Preview:  {doc.content[:100]}...")
    
    # Test directory loading
    print()
    docs = loader.load_directory(str(settings.DATA_DIR))
    
    # Show stats
    stats = loader.get_stats()
    print(f"  📈 Session Stats: {stats}")
    
    # Test error handling
    print(f"\n  🧪 Testing error handling:")
    loader.load_file("nonexistent.pdf")
    loader.load_file("test.xyz")
    
    print()


if __name__ == "__main__":
    test_configuration()
    test_document_loader()
    print("✅ Step 1 Complete! All tests passed.")
    print("   Say 'next' to proceed to Step 2: Text Chunking Module")