"""
Vector Store Module
===================
Manages ChromaDB vector database operations.

ChromaDB is used because:
- Free and open-source
- Runs locally (no cloud setup needed)
- Persistent storage on disk
- Built-in similarity search
- Easy to use Python API
"""

import os
import chromadb
from chromadb.config import Settings


# Default storage path for ChromaDB
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "chroma_db")
DEFAULT_COLLECTION_NAME = "rag_documents"


class VectorStore:
    """
    ChromaDB-based vector store for storing and querying document embeddings.
    
    Usage:
        store = VectorStore()
        store.add_documents(chunks, embeddings)
        results = store.query("What is AI?", query_embedding)
    """
    
    def __init__(self, db_path: str = DEFAULT_DB_PATH, 
                 collection_name: str = DEFAULT_COLLECTION_NAME):
        """
        Initialize ChromaDB client and collection.
        
        Args:
            db_path: Path to store the ChromaDB database on disk
            collection_name: Name of the collection to use
        """
        self.db_path = db_path
        self.collection_name = collection_name
        
        # Create persistent ChromaDB client
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}  # Use cosine similarity
        )
    
    def add_documents(self, chunks: list, embeddings: list) -> int:
        """
        Add document chunks and their embeddings to the vector store.
        
        Args:
            chunks: List of chunk dicts with 'text' and 'metadata'
            embeddings: List of embedding vectors (matching chunks order)
            
        Returns:
            Number of documents added
        """
        if not chunks or not embeddings:
            return 0
        
        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        
        # Get current count for unique IDs
        existing_count = self.collection.count()
        
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            doc_id = f"doc_{existing_count + i}"
            ids.append(doc_id)
            documents.append(chunk['text'])
            
            # ChromaDB metadata must be flat (no nested dicts/lists)
            flat_metadata = {}
            for key, value in chunk['metadata'].items():
                if isinstance(value, (str, int, float, bool)):
                    flat_metadata[key] = value
                else:
                    flat_metadata[key] = str(value)
            metadatas.append(flat_metadata)
        
        # Add to ChromaDB in batches
        batch_size = 100
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
        
        return len(ids)
    
    def query(self, query_embedding: list, top_k: int = 5) -> dict:
        """
        Query the vector store to find the most similar documents.
        
        Args:
            query_embedding: Embedding vector for the query
            top_k: Number of top results to return
            
        Returns:
            Dict with 'documents', 'metadatas', 'distances'
        """
        if self.collection.count() == 0:
            return {'documents': [[]], 'metadatas': [[]], 'distances': [[]]}
        
        # Ensure we don't request more results than available
        actual_k = min(top_k, self.collection.count())
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=actual_k,
            include=["documents", "metadatas", "distances"]
        )
        
        return results
    
    def get_collection_stats(self) -> dict:
        """
        Get statistics about the current collection.
        
        Returns:
            Dictionary with collection info
        """
        return {
            'collection_name': self.collection_name,
            'total_documents': self.collection.count(),
            'db_path': self.db_path,
        }
    
    def clear_collection(self):
        """
        Delete all documents from the collection.
        Useful for resetting the database.
        """
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def delete_by_source(self, source_name: str):
        """
        Delete all chunks from a specific source file.
        
        Args:
            source_name: The filename to delete chunks for
        """
        # Get all documents with this source
        results = self.collection.get(
            where={"source": source_name},
            include=[]
        )
        
        if results['ids']:
            self.collection.delete(ids=results['ids'])
