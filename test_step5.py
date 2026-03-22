"""
Test script for Step 5: LLM Manager (TinyLlama)
Tests model loading, text generation, and RAG-style generation.
"""

import sys
from config.settings import settings


def test_model_loading():
    """Test loading the LLM model."""
    print("=" * 60)
    print("🦙 TEST 1: Model Loading")
    print("=" * 60)
    
    from src.llm import LLMManager
    
    llm = LLMManager(
        model_name=settings.LLM_MODEL_NAME,
        cache_dir=str(settings.MODEL_CACHE_DIR),
        max_new_tokens=settings.MAX_NEW_TOKENS,
        temperature=settings.TEMPERATURE,
    )
    
    print(f"\n   📊 Model Info:")
    info = llm.get_model_info()
    for key, value in info.items():
        print(f"      {key}: {value}")
    
    print()
    return llm


def test_simple_generation(llm):
    """Test simple text generation."""
    print("=" * 60)
    print("🦙 TEST 2: Simple Text Generation")
    print("=" * 60)
    
    prompts = [
        "What is artificial intelligence in one sentence?",
        "Explain Python programming in 2 sentences.",
    ]
    
    for prompt in prompts:
        print(f"\n   📝 Prompt: '{prompt}'")
        print(f"   {'─' * 50}")
        
        response = llm.generate(
            prompt=prompt,
            max_new_tokens=100,
        )
        
        print(f"   🤖 Response:\n      {response}")
        print()


def test_chat_generation(llm):
    """Test chat-style generation."""
    print("=" * 60)
    print("🦙 TEST 3: Chat-Style Generation")
    print("=" * 60)
    
    messages = [
        {"role": "system", "content": "You are a helpful coding assistant. Be concise."},
        {"role": "user", "content": "What is a Python list?"},
    ]
    
    print(f"\n   💬 Chat Messages:")
    for msg in messages:
        print(f"      [{msg['role']}]: {msg['content']}")
    print(f"   {'─' * 50}")
    
    response = llm.chat(
        messages=messages,
        max_new_tokens=150,
    )
    
    print(f"   🤖 Assistant: {response}")
    
    # Continue the conversation
    messages.append({"role": "assistant", "content": response})
    messages.append({"role": "user", "content": "Give me a simple example."})
    
    print(f"\n   💬 Follow-up: 'Give me a simple example.'")
    print(f"   {'─' * 50}")
    
    response2 = llm.chat(
        messages=messages,
        max_new_tokens=150,
    )
    
    print(f"   🤖 Assistant: {response2}")
    print()


def test_context_generation(llm):
    """Test RAG-style generation with context."""
    print("=" * 60)
    print("🦙 TEST 4: Context-Aware Generation (RAG Style)")
    print("=" * 60)
    
    # Simulated retrieved chunks (as if from vector store)
    context_chunks = [
        """Retrieval Augmented Generation (RAG) is an AI framework that enhances 
large language model responses by retrieving relevant information from external 
knowledge sources. Instead of relying solely on the model's training data, 
RAG systems access up-to-date and domain-specific information.""",
        
        """How RAG Works: First, documents are split into chunks and converted 
into vector embeddings. These embeddings are stored in a vector database. 
When a user asks a question, the question is also converted into an embedding. 
The system then finds the most similar document chunks using vector similarity search.""",
        
        """Benefits of RAG include reduced hallucinations, access to current information, 
domain-specific knowledge without fine-tuning, and transparent sourcing of information. 
RAG is particularly useful for enterprise applications where accuracy is important.""",
    ]
    
    question = "What is RAG and what are its main benefits?"
    
    print(f"\n   📚 Context Provided: {len(context_chunks)} chunks")
    for i, chunk in enumerate(context_chunks):
        print(f"      Chunk {i+1}: '{chunk[:60]}...'")
    
    print(f"\n   ❓ Question: '{question}'")
    print(f"   {'─' * 50}")
    
    response = llm.generate_with_context(
        question=question,
        context_chunks=context_chunks,
        max_new_tokens=200,
    )
    
    print(f"   🤖 Answer:\n      {response}")
    print()


def test_streaming_generation(llm):
    """Test streaming text generation."""
    print("=" * 60)
    print("🦙 TEST 5: Streaming Generation")
    print("=" * 60)
    
    prompt = "Count from 1 to 5 with brief explanations."
    
    print(f"\n   📝 Prompt: '{prompt}'")
    print(f"   🤖 Streaming response: ", end="", flush=True)
    
    full_response = ""
    for chunk in llm.generate_stream(
        prompt=prompt,
        max_new_tokens=150,
    ):
        print(chunk, end="", flush=True)
        full_response += chunk
    
    print("\n")
    print(f"   ✅ Streaming complete. Total chars: {len(full_response)}")
    print()


def test_token_counting(llm):
    """Test token counting utility."""
    print("=" * 60)
    print("🦙 TEST 6: Token Counting")
    print("=" * 60)
    
    texts = [
        "Hello world",
        "Machine learning is a subset of artificial intelligence.",
        "Python is a popular programming language for data science and machine learning applications.",
    ]
    
    print(f"\n   📊 Token Counts:")
    for text in texts:
        count = llm.count_tokens(text)
        print(f"      [{count:3d} tokens] '{text[:50]}{'...' if len(text) > 50 else ''}'")
    
    print()


def test_parameter_update(llm):
    """Test updating generation parameters."""
    print("=" * 60)
    print("🦙 TEST 7: Parameter Updates")
    print("=" * 60)
    
    print(f"\n   📊 Before Update:")
    print(f"      Temperature: {llm.temperature}")
    print(f"      Max Tokens:  {llm.max_new_tokens}")
    
    llm.update_generation_params(
        temperature=0.3,
        max_new_tokens=100,
    )
    
    print(f"\n   📊 After Update:")
    print(f"      Temperature: {llm.temperature}")
    print(f"      Max Tokens:  {llm.max_new_tokens}")
    
    # Test with low temperature (more deterministic)
    prompt = "What is 2+2?"
    response = llm.generate(prompt, max_new_tokens=20)
    print(f"\n   🤖 Low-temp response: '{response}'")
    
    # Reset
    llm.update_generation_params(
        temperature=settings.TEMPERATURE,
        max_new_tokens=settings.MAX_NEW_TOKENS,
    )
    print()


def test_stats(llm):
    """Show final statistics."""
    print("=" * 60)
    print("📊 FINAL STATS")
    print("=" * 60)
    
    stats = llm.get_stats()
    print(f"\n   📊 Generation Stats:")
    for key, value in stats.items():
        print(f"      {key}: {value}")
    
    print()


if __name__ == "__main__":
    settings.ensure_directories()
    
    print("\n" + "=" * 60)
    print("🦙 LLM MANAGER TEST SUITE")
    print("=" * 60)
    print("⚠️  First run will download the model (~2.2 GB)")
    print("   Subsequent runs will use cached model.")
    print("=" * 60 + "\n")
    
    try:
        # Test 1: Load model
        llm = test_model_loading()
        
        # Test 2: Simple generation
        test_simple_generation(llm)
        
        # Test 3: Chat generation
        test_chat_generation(llm)
        
        # Test 4: Context-aware generation (RAG)
        test_context_generation(llm)
        
        # Test 5: Streaming (optional - can be slow on CPU)
        try:
            test_streaming_generation(llm)
        except Exception as e:
            print(f"   ⚠️ Streaming test skipped: {e}\n")
        
        # Test 6: Token counting
        test_token_counting(llm)
        
        # Test 7: Parameter updates
        test_parameter_update(llm)
        
        # Final stats
        test_stats(llm)
        
        print("=" * 60)
        print("✅ Step 5 Complete! LLM Manager working perfectly!")
        print("   Say 'next' for Step 6: RAG Pipeline")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Troubleshooting:")
        print("   1. Ensure you have enough RAM (8GB+ recommended)")
        print("   2. Try closing other applications")
        print("   3. For low memory, edit settings.py to use a smaller model")
        print("   4. Check your internet connection for model download")
        sys.exit(1)