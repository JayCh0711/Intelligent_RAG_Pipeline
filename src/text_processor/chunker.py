"""
Text Chunking Module
Splits documents into optimal, overlapping chunks for embedding and retrieval.

Supports multiple chunking strategies:
    1. Recursive Character Splitting (default - smartest)
    2. Sentence-based Splitting
    3. Fixed-size Splitting

Each chunk preserves metadata + positional information for traceability.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass, field
import re
import hashlib


@dataclass
class TextChunk:
    """Represents a single chunk of text with full metadata."""
    
    content: str
    chunk_id: str = ""
    chunk_index: int = 0
    total_chunks: int = 0
    
    # Source tracking
    source_doc_id: str = ""
    source_filename: str = ""
    
    # Position tracking
    start_char: int = 0
    end_char: int = 0
    
    # Extra metadata
    metadata: Dict = field(default_factory=dict)
    
    def __post_init__(self):
        """Generate unique chunk ID."""
        if not self.chunk_id:
            hash_input = f"{self.source_doc_id}_{self.chunk_index}_{self.content[:100]}"
            self.chunk_id = hashlib.md5(hash_input.encode()).hexdigest()[:12]
    
    @property
    def word_count(self) -> int:
        return len(self.content.split())
    
    @property
    def char_count(self) -> int:
        return len(self.content)
    
    def to_dict(self) -> Dict:
        """Convert chunk to dictionary (useful for vector store)."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "source_doc_id": self.source_doc_id,
            "source_filename": self.source_filename,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "word_count": self.word_count,
            **self.metadata,
        }
    
    def __repr__(self):
        preview = self.content[:60].replace("\n", " ")
        return (
            f"TextChunk(index={self.chunk_index}/{self.total_chunks}, "
            f"words={self.word_count}, preview='{preview}...')"
        )


class TextChunker:
    """
    Intelligent text chunking with multiple strategies.
    
    Usage:
        chunker = TextChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk_document(document)
        chunks = chunker.chunk_text("raw text here", metadata={...})
    """
    
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: str = "recursive",
    ):
        """
        Initialize TextChunker.
        
        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Number of overlapping characters between chunks.
            strategy: Chunking strategy - 'recursive', 'sentence', or 'fixed'.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        
        # Strategy registry
        self._strategies = {
            "recursive": self._recursive_split,
            "sentence": self._sentence_split,
            "fixed": self._fixed_split,
        }
        
        if strategy not in self._strategies:
            raise ValueError(
                f"Unknown strategy: '{strategy}'. "
                f"Choose from: {list(self._strategies.keys())}"
            )
        
        print(f"📏 TextChunker initialized.")
        print(f"   Strategy:     {strategy}")
        print(f"   Chunk size:   {chunk_size} chars")
        print(f"   Overlap:      {chunk_overlap} chars")
    
    # ── Public Methods ─────────────────────────────────────────
    
    def chunk_document(self, document) -> List[TextChunk]:
        """
        Chunk a Document object (from DocumentLoader).
        
        Args:
            document: Document object with .content and .metadata
            
        Returns:
            List of TextChunk objects with full traceability.
        """
        metadata = {
            "source_filename": document.metadata.get("filename", "unknown"),
            "file_type": document.metadata.get("file_type", "unknown"),
        }
        
        chunks = self.chunk_text(
            text=document.content,
            doc_id=document.doc_id,
            metadata=metadata,
        )
        
        return chunks
    
    def chunk_text(
        self,
        text: str,
        doc_id: str = "",
        metadata: Optional[Dict] = None,
    ) -> List[TextChunk]:
        """
        Chunk raw text into smaller pieces.
        
        Args:
            text: The text to chunk.
            doc_id: Source document ID for traceability.
            metadata: Additional metadata to attach to each chunk.
            
        Returns:
            List of TextChunk objects.
        """
        if not text or not text.strip():
            print("⚠️ Empty text provided, no chunks generated.")
            return []
        
        # Clean text
        text = self._preprocess_text(text)
        
        # Get the splitting function
        split_func = self._strategies[self.strategy]
        
        # Split into raw text pieces
        raw_chunks = split_func(text)
        
        # Convert to TextChunk objects with metadata
        chunks = self._build_chunks(
            raw_chunks=raw_chunks,
            original_text=text,
            doc_id=doc_id,
            metadata=metadata or {},
        )
        
        source = metadata.get("source_filename", "text") if metadata else "text"
        print(
            f"✅ Chunked '{source}' → {len(chunks)} chunks "
            f"(avg {self._avg_chunk_size(chunks)} chars each)"
        )
        
        return chunks
    
    def chunk_documents(self, documents: list) -> List[TextChunk]:
        """
        Chunk multiple documents at once.
        
        Args:
            documents: List of Document objects.
            
        Returns:
            Combined list of all TextChunks.
        """
        all_chunks = []
        
        print(f"\n📏 Chunking {len(documents)} documents...")
        print("─" * 50)
        
        for doc in documents:
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        
        print("─" * 50)
        print(f"📊 Total: {len(all_chunks)} chunks from {len(documents)} documents.\n")
        
        return all_chunks
    
    def get_chunk_stats(self, chunks: List[TextChunk]) -> Dict:
        """Get statistics about a list of chunks."""
        if not chunks:
            return {"total_chunks": 0}
        
        char_counts = [c.char_count for c in chunks]
        word_counts = [c.word_count for c in chunks]
        
        return {
            "total_chunks": len(chunks),
            "total_characters": sum(char_counts),
            "total_words": sum(word_counts),
            "avg_chunk_chars": round(sum(char_counts) / len(chunks), 1),
            "avg_chunk_words": round(sum(word_counts) / len(chunks), 1),
            "min_chunk_chars": min(char_counts),
            "max_chunk_chars": max(char_counts),
            "strategy_used": self.strategy,
            "chunk_size_setting": self.chunk_size,
            "overlap_setting": self.chunk_overlap,
        }
    
    # ── Splitting Strategies ───────────────────────────────────
    
    def _recursive_split(self, text: str) -> List[str]:
        """
        Recursively split text using a hierarchy of separators.
        This is the SMARTEST strategy - tries to keep paragraphs,
        then sentences, then words together.
        
        Separator hierarchy:
            1. Double newline (paragraph breaks)
            2. Single newline
            3. Sentence endings (. ! ?)
            4. Comma/semicolon
            5. Space (word boundary)
            6. Character level (last resort)
        """
        separators = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
        
        return self._recursive_split_helper(text, separators)
    
    def _recursive_split_helper(
        self, text: str, separators: List[str]
    ) -> List[str]:
        """Helper function for recursive splitting."""
        
        # Base case: text fits in one chunk
        if len(text) <= self.chunk_size:
            return [text.strip()] if text.strip() else []
        
        # Try each separator
        for i, separator in enumerate(separators):
            if separator == "":
                # Last resort: character-level split
                return self._force_split(text)
            
            if separator in text:
                # Split by this separator
                parts = text.split(separator)
                
                # Merge parts into chunks that fit the size limit
                chunks = []
                current_chunk = ""
                
                for part in parts:
                    # What the chunk would look like if we add this part
                    if current_chunk:
                        potential = current_chunk + separator + part
                    else:
                        potential = part
                    
                    if len(potential) <= self.chunk_size:
                        current_chunk = potential
                    else:
                        # Save current chunk
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        
                        # If this single part is too big, recurse with next separator
                        if len(part) > self.chunk_size:
                            sub_chunks = self._recursive_split_helper(
                                part, separators[i + 1:]
                            )
                            chunks.extend(sub_chunks)
                            current_chunk = ""
                        else:
                            current_chunk = part
                
                # Don't forget the last chunk
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                if chunks:
                    # Apply overlap
                    return self._apply_overlap(chunks)
        
        return [text.strip()] if text.strip() else []
    
    def _sentence_split(self, text: str) -> List[str]:
        """
        Split text by sentences, then group sentences into chunks.
        Good for preserving complete thoughts.
        """
        # Split into sentences
        sentence_pattern = r'(?<=[.!?])\s+'
        sentences = re.split(sentence_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return [text.strip()] if text.strip() else []
        
        # Group sentences into chunks
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if current_chunk:
                potential = current_chunk + " " + sentence
            else:
                potential = sentence
            
            if len(potential) <= self.chunk_size:
                current_chunk = potential
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                
                # Handle very long sentences
                if len(sentence) > self.chunk_size:
                    sub_chunks = self._force_split(sentence)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = sentence
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return self._apply_overlap(chunks)
    
    def _fixed_split(self, text: str) -> List[str]:
        """
        Simple fixed-size character splitting with overlap.
        Fastest but least intelligent.
        """
        chunks = []
        start = 0
        text_len = len(text)
        
        while start < text_len:
            end = start + self.chunk_size
            
            # Try to break at a word boundary
            if end < text_len:
                # Look for last space within the chunk
                last_space = text.rfind(" ", start, end)
                if last_space > start:
                    end = last_space
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # Move start forward (with overlap)
            start = end - self.chunk_overlap
            if start <= 0 and end >= text_len:
                break
            
            # Prevent infinite loop
            if start >= text_len:
                break
        
        return chunks
    
    # ── Helper Methods ─────────────────────────────────────────
    
    def _apply_overlap(self, chunks: List[str]) -> List[str]:
        """Apply overlap between consecutive chunks."""
        if self.chunk_overlap <= 0 or len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = [chunks[0]]
        
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i - 1]
            current_chunk = chunks[i]
            
            # Get the tail of previous chunk as overlap
            overlap_text = prev_chunk[-self.chunk_overlap:]
            
            # Find a clean break point in the overlap
            space_idx = overlap_text.find(" ")
            if space_idx != -1:
                overlap_text = overlap_text[space_idx + 1:]
            
            # Prepend overlap to current chunk
            if overlap_text and not current_chunk.startswith(overlap_text):
                overlapped = overlap_text + " " + current_chunk
                # Don't exceed chunk size too much
                if len(overlapped) <= self.chunk_size + self.chunk_overlap:
                    overlapped_chunks.append(overlapped.strip())
                else:
                    overlapped_chunks.append(current_chunk)
            else:
                overlapped_chunks.append(current_chunk)
        
        return overlapped_chunks
    
    def _force_split(self, text: str) -> List[str]:
        """Force split text at word boundaries when no separator works."""
        words = text.split()
        chunks = []
        current_chunk = ""
        
        for word in words:
            if current_chunk:
                potential = current_chunk + " " + word
            else:
                potential = word
            
            if len(potential) <= self.chunk_size:
                current_chunk = potential
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = word
        
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _build_chunks(
        self,
        raw_chunks: List[str],
        original_text: str,
        doc_id: str,
        metadata: Dict,
    ) -> List[TextChunk]:
        """Convert raw text pieces into TextChunk objects with metadata."""
        text_chunks = []
        total = len(raw_chunks)
        search_start = 0
        
        for i, content in enumerate(raw_chunks):
            # Find position in original text
            start_pos = original_text.find(content[:50], search_start)
            if start_pos == -1:
                start_pos = search_start
            end_pos = start_pos + len(content)
            search_start = max(start_pos + 1, search_start)
            
            chunk = TextChunk(
                content=content,
                chunk_index=i,
                total_chunks=total,
                source_doc_id=doc_id,
                source_filename=metadata.get("source_filename", ""),
                start_char=start_pos,
                end_char=end_pos,
                metadata=metadata,
            )
            
            text_chunks.append(chunk)
        
        return text_chunks
    
    @staticmethod
    def _preprocess_text(text: str) -> str:
        """Clean text before chunking."""
        # Normalize whitespace
        text = re.sub(r"\t", " ", text)
        text = re.sub(r" {3,}", " ", text)
        # Remove null bytes
        text = text.replace("\x00", "")
        return text.strip()
    
    @staticmethod
    def _avg_chunk_size(chunks: List[TextChunk]) -> int:
        """Calculate average chunk size."""
        if not chunks:
            return 0
        return round(sum(c.char_count for c in chunks) / len(chunks))