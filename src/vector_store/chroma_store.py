"""
Vector Store Module (ChromaDB)
Stores, indexes, and searches document embeddings using ChromaDB.

Features:
    - Persistent storage (survives restarts)
    - Semantic search by query text or vector
    - Metadata filtering
    - Collection management (create, delete, list)
    - Batch operations for efficiency
    - Duplicate detection
"""

from typing import List, Dict, Optional, Any
from pathlib import Path
import time
import chromadb
from chromadb.config import Settings as ChromaSettings


class ChromaStore:
    """
    Vector database manager using ChromaDB.
    
    Stores document chunks with their embeddings and metadata,
    enabling fast semantic search across all stored documents.
    
    Usage:
        store = ChromaStore(persist_dir="./data/vector_store")
        store.add_documents(embedded_chunks)
        results = store.search("What is machine learning?", n_results=3)
        store.delete_collection()
    """
    
    def __init__(
        self,
        persist_dir: str = "./data/vector_store",
        collection_name: str = "document_intelligence",
    ):
        """
        Initialize ChromaStore.
        
        Args:
            persist_dir: Directory to persist the vector database.
            collection_name: Name of the collection to use.
        """
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client = None
        self._collection = None
        self._embedding_function = None
        
        print(f"🗄️ ChromaStore initializing...")
        print(f"   Persist dir:  {self.persist_dir}")
        print(f"   Collection:   {self.collection_name}")
        
        # Initialize
        self._setup_client()
        self._setup_collection()
    
    # ── Setup Methods ──────────────────────────────────────────
    
    def _setup_client(self):
        """Initialize the ChromaDB client with persistent storage."""
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(
                anonymized_telemetry=False,
                allow_reset=True,
            ),
        )
        
        print(f"   ✅ ChromaDB client ready.")
    
    def _setup_collection(self):
        """Get or create the collection."""
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "description": "Document Intelligence knowledge base",
                "hnsw:space": "cosine",  # Use cosine similarity
            },
        )
        
        count = self._collection.count()
        print(f"   ✅ Collection '{self.collection_name}' ready ({count} existing documents).")
    
    # ── Add Documents ──────────────────────────────────────────
    
    def add_documents(
        self,
        embedded_chunks: List[Dict],
        batch_size: int = 100,
    ) -> Dict:
        """
        Add embedded chunks to the vector store.
        
        Args:
            embedded_chunks: List of dicts from EmbeddingManager.embed_chunks()
                Each dict has: chunk_id, content, embedding, metadata
            batch_size: Number of documents to add per batch.
            
        Returns:
            Dict with operation statistics.
        """
        if not embedded_chunks:
            print("⚠️ No chunks to add.")
            return {"added": 0, "skipped": 0}
        
        start_time = time.time()
        added = 0
        skipped = 0
        duplicates = 0
        
        # Get existing IDs to avoid duplicates
        existing_ids = set(self._get_existing_ids())
        
        # Prepare batches
        ids = []
        embeddings = []
        documents = []
        metadatas = []
        
        for chunk in embedded_chunks:
            chunk_id = chunk["chunk_id"]
            
            # Skip duplicates
            if chunk_id in existing_ids:
                duplicates += 1
                continue
            
            # Prepare metadata (ChromaDB only accepts str, int, float, bool)
            clean_metadata = self._clean_metadata(chunk.get("metadata", {}))
            
            ids.append(chunk_id)
            embeddings.append(chunk["embedding"])
            documents.append(chunk["content"])
            metadatas.append(clean_metadata)
        
        if not ids:
            print(f"⚠️ All {duplicates} chunks already exist. Nothing to add.")
            return {"added": 0, "skipped": duplicates, "duplicates": duplicates}
        
        # Add in batches
        total_to_add = len(ids)
        
        for i in range(0, total_to_add, batch_size):
            batch_end = min(i + batch_size, total_to_add)
            
            self._collection.add(
                ids=ids[i:batch_end],
                embeddings=embeddings[i:batch_end],
                documents=documents[i:batch_end],
                metadatas=metadatas[i:batch_end],
            )
            
            added += batch_end - i
        
        elapsed = time.time() - start_time
        
        result = {
            "added": added,
            "duplicates": duplicates,
            "total_in_store": self._collection.count(),
            "time_seconds": round(elapsed, 2),
        }
        
        print(f"✅ Added {added} chunks to vector store. ({duplicates} duplicates skipped)")
        print(f"   Total documents in store: {result['total_in_store']}")
        print(f"   Time: {elapsed:.2f}s")
        
        return result
    
    def add_single(
        self,
        chunk_id: str,
        content: str,
        embedding: List[float],
        metadata: Optional[Dict] = None,
    ) -> bool:
        """
        Add a single document to the vector store.
        
        Args:
            chunk_id: Unique ID for the chunk.
            content: The text content.
            embedding: The embedding vector.
            metadata: Additional metadata.
            
        Returns:
            True if added, False if duplicate.
        """
        # Check for duplicate
        existing = self._get_existing_ids()
        if chunk_id in existing:
            return False
        
        clean_metadata = self._clean_metadata(metadata or {})
        
        self._collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[clean_metadata],
        )
        
        return True
    
    # ── Search Methods ─────────────────────────────────────────
    
    def search(
        self,
        query_embedding: List[float],
        n_results: int = 3,
        where: Optional[Dict] = None,
        where_document: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Search the vector store using a query embedding.
        
        Args:
            query_embedding: The query vector.
            n_results: Number of results to return.
            where: Metadata filter (e.g., {"source_filename": "doc.pdf"}).
            where_document: Document content filter.
            
        Returns:
            List of dicts with 'chunk_id', 'content', 'metadata', 'distance', 'score'.
        """
        if self._collection.count() == 0:
            print("⚠️ Vector store is empty. Add documents first.")
            return []
        
        # Ensure n_results doesn't exceed collection size
        n_results = min(n_results, self._collection.count())
        
        # Build query parameters
        query_params = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        
        if where:
            query_params["where"] = where
        if where_document:
            query_params["where_document"] = where_document
        
        # Execute search
        results = self._collection.query(**query_params)
        
        # Format results
        formatted = self._format_results(results)
        
        return formatted
    
    def search_by_text(
        self,
        query_text: str,
        embedding_manager,
        n_results: int = 3,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        Search using text query (auto-embeds the query).
        
        Args:
            query_text: The search query in natural language.
            embedding_manager: EmbeddingManager instance to embed the query.
            n_results: Number of results to return.
            where: Metadata filter.
            
        Returns:
            List of search results.
        """
        # Embed the query
        query_embedding = embedding_manager.embed_text(query_text).tolist()
        
        # Search
        results = self.search(
            query_embedding=query_embedding,
            n_results=n_results,
            where=where,
        )
        
        return results
    
    # ── Collection Management ──────────────────────────────────
    
    def get_collection_info(self) -> Dict:
        """Get information about the current collection."""
        return {
            "collection_name": self.collection_name,
            "total_documents": self._collection.count(),
            "persist_dir": str(self.persist_dir),
        }
    
    def get_all_documents(
        self,
        limit: Optional[int] = None,
    ) -> List[Dict]:
        """
        Retrieve all documents from the collection.
        
        Args:
            limit: Maximum number of documents to return.
            
        Returns:
            List of document dicts.
        """
        count = self._collection.count()
        
        if count == 0:
            return []
        
        if limit:
            count = min(count, limit)
        
        results = self._collection.get(
            limit=count,
            include=["documents", "metadatas"],
        )
        
        documents = []
        for i in range(len(results["ids"])):
            documents.append({
                "chunk_id": results["ids"][i],
                "content": results["documents"][i],
                "metadata": results["metadatas"][i] if results["metadatas"] else {},
            })
        
        return documents
    
    def get_document_by_id(self, chunk_id: str) -> Optional[Dict]:
        """Get a specific document by its chunk ID."""
        try:
            result = self._collection.get(
                ids=[chunk_id],
                include=["documents", "metadatas"],
            )
            
            if result["ids"]:
                return {
                    "chunk_id": result["ids"][0],
                    "content": result["documents"][0],
                    "metadata": result["metadatas"][0] if result["metadatas"] else {},
                }
        except Exception:
            pass
        
        return None
    
    def delete_document(self, chunk_id: str) -> bool:
        """Delete a document by its chunk ID."""
        try:
            self._collection.delete(ids=[chunk_id])
            return True
        except Exception:
            return False
    
    def delete_by_source(self, source_filename: str) -> int:
        """
        Delete all chunks from a specific source file.
        
        Args:
            source_filename: The filename to remove chunks for.
            
        Returns:
            Number of chunks deleted.
        """
        # Get all documents with this source
        all_docs = self.get_all_documents()
        ids_to_delete = [
            doc["chunk_id"]
            for doc in all_docs
            if doc.get("metadata", {}).get("source_filename") == source_filename
        ]
        
        if ids_to_delete:
            self._collection.delete(ids=ids_to_delete)
            print(f"🗑️ Deleted {len(ids_to_delete)} chunks from '{source_filename}'")
        
        return len(ids_to_delete)
    
    def delete_collection(self):
        """Delete the entire collection and recreate it."""
        self._client.delete_collection(self.collection_name)
        self._setup_collection()
        print(f"🗑️ Collection '{self.collection_name}' deleted and recreated.")
    
    def list_collections(self) -> List[str]:
        """List all collections in the database."""
        collections = self._client.list_collections()
        return [col.name for col in collections]
    
    def list_sources(self) -> List[str]:
        """List all unique source filenames in the collection."""
        all_docs = self.get_all_documents()
        sources = set()
        
        for doc in all_docs:
            source = doc.get("metadata", {}).get("source_filename", "unknown")
            sources.add(source)
        
        return sorted(list(sources))
    
    # ── Helper Methods ─────────────────────────────────────────
    
    def _get_existing_ids(self) -> List[str]:
        """Get all existing document IDs in the collection."""
        count = self._collection.count()
        if count == 0:
            return []
        
        result = self._collection.get(limit=count)
        return result["ids"]
    
    @staticmethod
    def _clean_metadata(metadata: Dict) -> Dict:
        """
        Clean metadata for ChromaDB compatibility.
        ChromaDB only accepts: str, int, float, bool values.
        """
        clean = {}
        
        for key, value in metadata.items():
            if key == "content":
                continue  # Skip content, stored separately
            
            if isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif isinstance(value, list):
                clean[key] = str(value)  # Convert lists to string
            elif value is None:
                clean[key] = ""
            else:
                clean[key] = str(value)
        
        return clean
    
    @staticmethod
    def _format_results(raw_results: Dict) -> List[Dict]:
        """Format ChromaDB raw results into clean dicts."""
        formatted = []
        
        if not raw_results["ids"] or not raw_results["ids"][0]:
            return []
        
        ids = raw_results["ids"][0]
        documents = raw_results["documents"][0] if raw_results.get("documents") else []
        metadatas = raw_results["metadatas"][0] if raw_results.get("metadatas") else []
        distances = raw_results["distances"][0] if raw_results.get("distances") else []
        
        for i in range(len(ids)):
            # Convert distance to similarity score (cosine distance → similarity)
            distance = distances[i] if i < len(distances) else 0
            similarity_score = round(1 - distance, 4)  # cosine: similarity = 1 - distance
            
            formatted.append({
                "rank": i + 1,
                "chunk_id": ids[i],
                "content": documents[i] if i < len(documents) else "",
                "metadata": metadatas[i] if i < len(metadatas) else {},
                "distance": round(distance, 4),
                "similarity_score": similarity_score,
            })
        
        return formatted
    
    def __repr__(self):
        count = self._collection.count() if self._collection else 0
        return (
            f"ChromaStore(collection='{self.collection_name}', "
            f"documents={count}, persist='{self.persist_dir}')"
        )