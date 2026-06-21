"""
Embeddings Module
=================
Generates vector embeddings for text chunks using sentence-transformers.

Model: all-MiniLM-L6-v2
- Produces 384-dimensional embeddings
- Fast and lightweight
- Good balance of speed and quality
- Free, runs locally (no API key needed)
"""

from sentence_transformers import SentenceTransformer

# Default embedding model
DEFAULT_MODEL = "all-MiniLM-L6-v2"


class EmbeddingGenerator:
    """
    Wrapper class for generating embeddings using sentence-transformers.
    
    Usage:
        generator = EmbeddingGenerator()
        embeddings = generator.generate(["Hello world", "How are you?"])
    """
    
    def __init__(self, model_name: str = DEFAULT_MODEL):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the sentence-transformer model to use
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dimension = self.model.get_sentence_embedding_dimension()
    
    def generate(self, texts: list, batch_size: int = 32, 
                 show_progress: bool = False) -> list:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            batch_size: Number of texts to process at once
            show_progress: Whether to show a progress bar
            
        Returns:
            List of embedding vectors (each is a list of floats)
        """
        if not texts:
            return []
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        # Convert numpy arrays to lists for JSON serialization
        return embeddings.tolist()
    
    def generate_single(self, text: str) -> list:
        """
        Generate embedding for a single text string.
        
        Args:
            text: Text string to embed
            
        Returns:
            Embedding vector as a list of floats
        """
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    def get_model_info(self) -> dict:
        """
        Get information about the current embedding model.
        
        Returns:
            Dictionary with model details
        """
        return {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dimension,
            'max_seq_length': self.model.max_seq_length,
        }
