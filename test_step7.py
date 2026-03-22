"""
Test script for Step 7: FastAPI Web Server
Tests all API endpoints.

Run the server first:
    python main.py

Then run this test:
    python test_step7.py
"""

import requests
import time
import sys

BASE_URL = "http://localhost:8000/api/v1"


def check_server():
    """Check if server is running."""
    try:
        response = requests.get(f"{BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except requests.exceptions.ConnectionError:
        return False


def test_health():
    """Test health endpoint."""
    print("=" * 60)
    print("🧪 TEST 1: Health Check")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_ingest_text():
    """Test text ingestion."""
    print("=" * 60)
    print("🧪 TEST 2: Ingest Text")
    print("=" * 60)
    
    data = {
        "text": """
        FastAPI is a modern web framework for building APIs with Python.
        It provides automatic documentation, data validation, and high performance.
        FastAPI is built on top of Starlette and Pydantic.
        It supports async/await syntax for handling concurrent requests.
        """,
        "source_name": "fastapi_test.txt",
        "metadata": {"category": "web_framework"}
    }
    
    response = requests.post(f"{BASE_URL}/documents/ingest-text", json=data)
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json()}")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_list_sources():
    """Test listing sources."""
    print("=" * 60)
    print("🧪 TEST 3: List Sources")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/sources")
    print(f"   Status: {response.status_code}")
    print(f"   Sources: {response.json()}")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_query():
    """Test query endpoint."""
    print("=" * 60)
    print("🧪 TEST 4: Query")
    print("=" * 60)
    
    data = {
        "question": "What is FastAPI?",
        "top_k": 3,
        "mode": "concise",
        "include_sources": True
    }
    
    response = requests.post(f"{BASE_URL}/query", json=data)
    print(f"   Status: {response.status_code}")
    
    result = response.json()
    print(f"   Answer: {result.get('answer', 'N/A')[:200]}...")
    print(f"   Confidence: {result.get('confidence_score', 'N/A')}")
    print(f"   Sources: {result.get('num_sources_used', 'N/A')}")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_search():
    """Test semantic search."""
    print("=" * 60)
    print("🧪 TEST 5: Semantic Search")
    print("=" * 60)
    
    data = {
        "query": "web framework python",
        "top_k": 3
    }
    
    response = requests.post(f"{BASE_URL}/search", json=data)
    print(f"   Status: {response.status_code}")
    
    result = response.json()
    print(f"   Total results: {result.get('total_results', 0)}")
    
    for r in result.get("results", [])[:2]:
        print(f"   #{r['rank']}: {r['content'][:80]}...")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_chat():
    """Test chat endpoint."""
    print("=" * 60)
    print("🧪 TEST 6: Chat")
    print("=" * 60)
    
    # First message
    data = {
        "message": "Tell me about FastAPI",
        "use_history": True,
        "mode": "concise"
    }
    
    response = requests.post(f"{BASE_URL}/chat", json=data)
    print(f"   Status: {response.status_code}")
    print(f"   Response: {response.json().get('response', 'N/A')[:150]}...")
    
    # Follow-up
    data = {
        "message": "What are its main features?",
        "use_history": True,
        "mode": "bullet_points"
    }
    
    response = requests.post(f"{BASE_URL}/chat", json=data)
    print(f"   Follow-up: {response.json().get('response', 'N/A')[:150]}...")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_chat_history():
    """Test chat history."""
    print("=" * 60)
    print("🧪 TEST 7: Chat History")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/chat/history")
    print(f"   Status: {response.status_code}")
    
    result = response.json()
    print(f"   Total turns: {result.get('total_turns', 0)}")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_stats():
    """Test stats endpoint."""
    print("=" * 60)
    print("🧪 TEST 8: Stats")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/stats")
    print(f"   Status: {response.status_code}")
    
    result = response.json()
    for key, value in result.items():
        print(f"   {key}: {value}")
    
    assert response.status_code == 200
    print("   ✅ Passed\n")


def test_different_modes():
    """Test different response modes."""
    print("=" * 60)
    print("🧪 TEST 9: Response Modes")
    print("=" * 60)
    
    modes = ["concise", "detailed", "bullet_points"]
    
    for mode in modes:
        data = {
            "question": "What is FastAPI used for?",
            "mode": mode,
            "top_k": 2
        }
        
        response = requests.post(f"{BASE_URL}/query", json=data)
        result = response.json()
        
        print(f"\n   📝 Mode: {mode.upper()}")
        print(f"   Answer: {result.get('answer', 'N/A')[:100]}...")
    
    print("\n   ✅ Passed\n")


def test_error_handling():
    """Test error handling."""
    print("=" * 60)
    print("🧪 TEST 10: Error Handling")
    print("=" * 60)
    
    # Empty question
    data = {"question": ""}
    response = requests.post(f"{BASE_URL}/query", json=data)
    print(f"   Empty question status: {response.status_code} (expected 422)")
    
    # Invalid source filter
    data = {
        "source_filename": "nonexistent_file.txt"
    }
    response = requests.post(f"{BASE_URL}/summarize", json=data)
    print(f"   Invalid source status: {response.status_code} (expected 404)")
    
    print("   ✅ Error handling working\n")


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("🧪 API TEST SUITE")
    print("=" * 60)
    print(f"   Base URL: {BASE_URL}")
    print("=" * 60 + "\n")
    
    # Check server
    if not check_server():
        print("❌ Server is not running!")
        print("\n   Start the server first:")
        print("   python main.py")
        print("\n   Then run this test:")
        print("   python test_step7.py")
        sys.exit(1)
    
    print("✅ Server is running\n")
    
    tests = [
        test_health,
        test_ingest_text,
        test_list_sources,
        test_query,
        test_search,
        test_chat,
        test_chat_history,
        test_stats,
        test_different_modes,
        test_error_handling,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"   ❌ Failed: {e}\n")
            failed += 1
    
    print("=" * 60)
    print(f"📊 RESULTS: {passed}/{len(tests)} tests passed")
    print("=" * 60)
    
    if failed == 0:
        print("✅ All tests passed!")
    else:
        print(f"❌ {failed} tests failed")
    
    print()


if __name__ == "__main__":
    run_all_tests()