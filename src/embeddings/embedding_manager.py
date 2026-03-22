"""
Embedding Manager Module
Converts text into vector embeddings using HuggingFace sentence-transformers.

Features:
    - Local model loading (no API keys needed)
    - Single text & batch embedding
    - Similarity computation
    - GPU/CPU auto-detection
    - Model caching for fast reloads
"""

from typing import List, Dict, Optional, Union, Tuple
import numpy as np
import time
import os

from sentence_transformers import SentenceTransformer, util


class EmbeddingManager:
    """
    Manages text embedding using sentence-transformers.
    
    Converts text chunks into dense vector representations
    that capture semantic meaning. Similar texts produce
    similar vectors, enabling semantic search.
    
    Usage:
        em = EmbeddingManager()
        vector = em.embed_text("Hello world")
        vectors = em.embed_batch(["text1", "text2", "text3"])
        score = em.compute_similarity("query", "document text")
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize EmbeddingManager.
        
        Args:
            model_name: HuggingFace model name for embeddings.
            cache_dir: Directory to cache the downloaded model.
            device: 'cuda', 'cpu', or None for auto-detection.
        """
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None
        self._device = device
        self._embedding_dimension = None
        self._total_embeddings_created = 0
        
        print(f"🧠 EmbeddingManager initializing...")
        print(f"   Model: {model_name}")
        
        # Load model immediately
        self._load_model()
    
    # ── Model Loading ──────────────────────────────────────────
    
    def _load_model(self):
        """Load the sentence transformer model."""
        start_time = time.time()
        
        try:
            # Set cache directory if provided
            if self.cache_dir:
                os.environ["SENTENCE_TRANSFORMERS_HOME"] = self.cache_dir
            
            # Load model (auto-downloads on first run)
            self._model = SentenceTransformer(
                self.model_name,
                cache_folder=self.cache_dir,
                device=self._device,
            )
            
            # Get embedding dimension
            self._embedding_dimension = self._model.get_sentence_embedding_dimension()
            
            # Detect device being used
            self._device = str(self._model.device)
            
            elapsed = time.time() - start_time
            
            print(f"   Device: {self._device}")
            print(f"   Dimension: {self._embedding_dimension}")
            print(f"   ✅ Model loaded in {elapsed:.2f}s")
            
        except Exception as e:
            print(f"   ❌ Failed to load model: {str(e)}")
            raise
    
    # ── Core Embedding Methods ─────────────────────────────────
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Create embedding for a single text.
        
        Args:
            text: The text to embed.
            
        Returns:
            Numpy array of shape (embedding_dimension,)
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text.")
        
        embedding = self._model.encode(
            text,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
        )
        
        self._total_embeddings_created += 1
        
        return embedding
    
    def embed_batch(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Create embeddings for multiple texts efficiently.
        
        Args:
            texts: List of texts to embed.
            batch_size: Number of texts to process at once.
            show_progress: Whether to show progress bar.
            
        Returns:
            Numpy array of shape (num_texts, embedding_dimension)
        """
        if not texts:
            raise ValueError("Cannot embed empty list.")
        
        # Filter empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        
        if len(valid_texts) != len(texts):
            print(f"   ⚠️ Skipped {len(texts) - len(valid_texts)} empty texts.")
        
        start_time = time.time()
        
        embeddings = self._model.encode(
            valid_texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
            normalize_embeddings=True,
        )
        
        elapsed = time.time() - start_time
        self._total_embeddings_created += len(valid_texts)
        
        print(
            f"   ✅ Embedded {len(valid_texts)} texts in {elapsed:.2f}s "
            f"({len(valid_texts)/max(elapsed,0.001):.1f} texts/sec)"
        )
        
        return embeddings
    
    def embed_chunks(self, chunks: list) -> List[Dict]:
        """
        Embed TextChunk objects and return list of dicts ready for vector store.
        
        Args:
            chunks: List of TextChunk objects.
            
        Returns:
            List of dicts with 'chunk_id', 'content', 'embedding', 'metadata'.
        """
        if not chunks:
            return []
        
        print(f"\n🧠 Embedding {len(chunks)} chunks...")
        
        # Extract texts from chunks
        texts = [chunk.content for chunk in chunks]
        
        # Batch embed
        embeddings = self.embed_batch(texts, show_progress=True)
        
        # Combine chunks with their embeddings
        results = []
        for chunk, embedding in zip(chunks, embeddings):
            results.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "embedding": embedding.tolist(),  # Convert to list for storage
                "metadata": chunk.to_dict(),
            })
        
        print(f"   📦 Prepared {len(results)} embedded chunks for vector store.\n")
        
        return results
    
    # ── Similarity Methods ─────────────────────────────────────
    
    def compute_similarity(
        self,
        text1: str,
        text2: str,
    ) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text.
            text2: Second text.
            
        Returns:
            Similarity score between -1 and 1 (higher = more similar).
        """
        emb1 = self.embed_text(text1)
        emb2 = self.embed_text(text2)
        
        similarity = util.cos_sim(emb1, emb2).item()
        
        return round(similarity, 4)
    
    def compute_similarities(
        self,
        query: str,
        documents: List[str],
    ) -> List[Tuple[int, float, str]]:
        """
        Compute similarity between a query and multiple documents.
        Returns results sorted by similarity (highest first).
        
        Args:
            query: The query text.
            documents: List of document texts to compare against.
            
        Returns:
            List of tuples: (index, similarity_score, document_text)
        """
        # Embed query
        query_embedding = self.embed_text(query)
        
        # Embed all documents
        doc_embeddings = self.embed_batch(documents, show_progress=False)
        
        # Compute similarities
        similarities = util.cos_sim(query_embedding, doc_embeddings)[0]
        
        # Create sorted results
        results = []
        for idx, (score, doc) in enumerate(zip(similarities, documents)):
            results.append((idx, round(score.item(), 4), doc))
        
        # Sort by similarity (highest first)
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def find_most_similar(
        self,
        query: str,
        documents: List[str],
        top_k: int = 3,
    ) -> List[Dict]:
        """
        Find the most similar documents to a query.
        
        Args:
            query: The search query.
            documents: List of documents to search through.
            top_k: Number of top results to return.
            
        Returns:
            List of dicts with 'rank', 'index', 'score', 'text'.
        """
        results = self.compute_similarities(query, documents)
        
        top_results = []
        for rank, (idx, score, text) in enumerate(results[:top_k]):
            top_results.append({
                "rank": rank + 1,
                "index": idx,
                "score": score,
                "text": text,
            })
        
        return top_results
    
    # ── Properties & Stats ─────────────────────────────────────
    
    @property
    def embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model."""
        return self._embedding_dimension
    
    @property
    def device(self) -> str:
        """Get the device the model is running on."""
        return self._device
    
    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready."""
        return self._model is not None
    
    def get_stats(self) -> Dict:
        """Get statistics about the embedding manager."""
        return {
            "model_name": self.model_name,
            "device": self._device,
            "embedding_dimension": self._embedding_dimension,
            "total_embeddings_created": self._total_embeddings_created,
            "model_loaded": self.is_loaded,
        }
    
    def __repr__(self):
        return (
            f"EmbeddingManager(model='{self.model_name}', "
            f"dim={self._embedding_dimension}, device='{self._device}')"
        )