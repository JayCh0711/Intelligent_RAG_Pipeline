"""
Document Loader Module
Handles loading and extracting text from PDF, TXT, and DOCX files.
Supports both single file and batch directory loading.
"""

from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime
import hashlib

# Document processing libraries
import PyPDF2
import docx


@dataclass
class Document:
    """Represents a loaded document with metadata."""
    
    content: str
    metadata: Dict = field(default_factory=dict)
    doc_id: str = ""
    
    def __post_init__(self):
        """Generate a unique document ID based on content hash."""
        if not self.doc_id:
            self.doc_id = hashlib.md5(
                self.content[:500].encode()
            ).hexdigest()[:12]
    
    @property
    def word_count(self) -> int:
        return len(self.content.split())
    
    @property
    def char_count(self) -> int:
        return len(self.content)
    
    def __repr__(self):
        source = self.metadata.get("source", "unknown")
        return f"Document(source='{source}', words={self.word_count}, id='{self.doc_id}')"


class DocumentLoader:
    """
    Universal document loader supporting multiple file formats.
    
    Supported formats:
        - PDF (.pdf)
        - Text (.txt)  
        - Word (.docx)
    
    Usage:
        loader = DocumentLoader()
        doc = loader.load_file("path/to/file.pdf")
        docs = loader.load_directory("path/to/folder/")
    """
    
    def __init__(self):
        self._loaders = {
            ".pdf": self._load_pdf,
            ".txt": self._load_txt,
            ".docx": self._load_docx,
        }
        self._loaded_docs: List[Document] = []
        print("DocumentLoader initialized.")
        print(f"   Supported formats: {list(self._loaders.keys())}")
    
    # ── Public Methods ─────────────────────────────────────────
    
    def load_file(self, file_path: str) -> Optional[Document]:
        """
        Load a single file and return a Document object.
        
        Args:
            file_path: Path to the file to load.
            
        Returns:
            Document object or None if loading fails.
        """
        path = Path(file_path)
        
        # Validation
        if not path.exists():
            print(f"File not found: {path}")
            return None
        
        if path.suffix.lower() not in self._loaders:
            print(f"Unsupported format: {path.suffix}")
            print(f"   Supported: {list(self._loaders.keys())}")
            return None
        
        try:
            # Get the appropriate loader function
            loader_func = self._loaders[path.suffix.lower()]
            content = loader_func(path)
            
            if not content or not content.strip():
                print(f"No content extracted from: {path.name}")
                return None
            
            # Clean the content
            content = self._clean_text(content)
            
            # Build metadata
            metadata = {
                "source": str(path.absolute()),
                "filename": path.name,
                "file_type": path.suffix.lower(),
                "file_size_bytes": path.stat().st_size,
                "loaded_at": datetime.now().isoformat(),
            }
            
            doc = Document(content=content, metadata=metadata)
            self._loaded_docs.append(doc)
            
            print(f"Loaded: {path.name} ({doc.word_count} words)")
            return doc
            
        except Exception as e:
            print(f"Error loading {path.name}: {str(e)}")
            return None
    
    def load_directory(self, dir_path: str) -> List[Document]:
        """
        Load all supported documents from a directory.
        
        Args:
            dir_path: Path to the directory.
            
        Returns:
            List of Document objects.
        """
        path = Path(dir_path)
        
        if not path.exists() or not path.is_dir():
            print(f"Directory not found: {path}")
            return []
        
        documents = []
        supported_files = []
        
        # Collect all supported files
        for ext in self._loaders.keys():
            supported_files.extend(path.glob(f"*{ext}"))
        
        if not supported_files:
            print(f"No supported files found in: {path}")
            return []
        
        print(f"\nFound {len(supported_files)} files in '{path.name}'")
        print("─" * 50)
        
        for file_path in sorted(supported_files):
            doc = self.load_file(str(file_path))
            if doc:
                documents.append(doc)
        
        print("─" * 50)
        print(f"Loaded {len(documents)}/{len(supported_files)} files successfully.\n")
        
        return documents
    
    def get_loaded_documents(self) -> List[Document]:
        """Return all documents loaded in this session."""
        return self._loaded_docs.copy()
    
    def get_stats(self) -> Dict:
        """Get statistics about loaded documents."""
        if not self._loaded_docs:
            return {"total_documents": 0}
        
        return {
            "total_documents": len(self._loaded_docs),
            "total_words": sum(doc.word_count for doc in self._loaded_docs),
            "total_characters": sum(doc.char_count for doc in self._loaded_docs),
            "file_types": list(set(
                doc.metadata.get("file_type", "unknown") 
                for doc in self._loaded_docs
            )),
            "documents": [repr(doc) for doc in self._loaded_docs],
        }
    
    # ── Private Loader Methods ─────────────────────────────────
    
    def _load_pdf(self, path: Path) -> str:
        """Extract text from a PDF file."""
        text_parts = []
        
        with open(path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            
            for page_num, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        
        return "\n\n".join(text_parts)
    
    def _load_txt(self, path: Path) -> str:
        """Load text from a plain text file."""
        encodings = ["utf-8", "latin-1", "cp1252"]
        
        for encoding in encodings:
            try:
                return path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"Could not decode {path.name} with any supported encoding.")
    
    def _load_docx(self, path: Path) -> str:
        """Extract text from a Word document."""
        doc = docx.Document(str(path))
        paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
        return "\n\n".join(paragraphs)
    
    # ── Text Cleaning ──────────────────────────────────────────
    
    @staticmethod
    def _clean_text(text: str) -> str:
        """Clean and normalize extracted text."""
        import re
        
        # Replace multiple newlines with double newline
        text = re.sub(r"\n{3,}", "\n\n", text)
        
        # Replace multiple spaces with single space
        text = re.sub(r" {2,}", " ", text)
        
        # Remove leading/trailing whitespace from each line
        lines = [line.strip() for line in text.split("\n")]
        text = "\n".join(lines)
        
        return text.strip()