"""
Retriever Module
================
Implements the retrieval system that fetches top relevant chunks
based on user queries using similarity search.

The retriever:
1. Takes a user query
2. Generates an embedding for the query
3. Searches the vector store for similar chunks
4. Returns ranked results with relevance scores and source references
"""


class Retriever:
    """
    Retrieval system for fetching relevant document chunks.
    
    Connects the embedding generator and vector store to find
    the most relevant context for a given query.
    
    Usage:
        retriever = Retriever(embedding_generator, vector_store)
        results = retriever.retrieve("What is machine learning?")
    """
    
    def __init__(self, embedding_generator, vector_store, top_k: int = 5):
        """
        Initialize the retriever.
        
        Args:
            embedding_generator: EmbeddingGenerator instance
            vector_store: VectorStore instance
            top_k: Default number of results to return
        """
        self.embedding_generator = embedding_generator
        self.vector_store = vector_store
        self.top_k = top_k
    
    def retrieve(self, query: str, top_k: int = None) -> list:
        """
        Retrieve the most relevant document chunks for a query.
        
        Args:
            query: User's question/query string
            top_k: Number of results to return (overrides default)
            
        Returns:
            List of dicts, each containing:
            - 'text': The chunk text
            - 'source': Source filename
            - 'score': Relevance score (lower distance = more relevant)
            - 'metadata': Full metadata dict
        """
        k = top_k or self.top_k
        
        # Step 1: Generate embedding for the query
        query_embedding = self.embedding_generator.generate_single(query)
        
        # Step 2: Search vector store
        raw_results = self.vector_store.query(query_embedding, top_k=k)
        
        # Step 3: Format results
        results = []
        
        if raw_results['documents'] and raw_results['documents'][0]:
            documents = raw_results['documents'][0]
            metadatas = raw_results['metadatas'][0]
            distances = raw_results['distances'][0]
            
            for doc, meta, dist in zip(documents, metadatas, distances):
                # Convert cosine distance to similarity score (0-1)
                # ChromaDB returns distance, so similarity = 1 - distance
                similarity_score = round(1 - dist, 4)
                
                results.append({
                    'text': doc,
                    'source': meta.get('source', 'Unknown'),
                    'score': similarity_score,
                    'page_number': meta.get('page_number', 'N/A'),
                    'chunk_id': meta.get('chunk_id', 'N/A'),
                    'metadata': meta,
                })
        
        return results
    
    def retrieve_with_context(self, query: str, top_k: int = None) -> str:
        """
        Retrieve relevant chunks and format them as a context string
        ready to be sent to the LLM.
        
        Args:
            query: User's question
            top_k: Number of results to fetch
            
        Returns:
            Formatted context string with source references
        """
        results = self.retrieve(query, top_k)
        
        if not results:
            return "No relevant information found in the uploaded documents."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source_info = f"[Source: {result['source']}"
            if result['page_number'] != 'N/A':
                source_info += f", Page {result['page_number']}"
            source_info += f", Relevance: {result['score']:.1%}]"
            
            context_parts.append(
                f"--- Context {i} {source_info} ---\n{result['text']}"
            )
        
        return "\n\n".join(context_parts)
    
    def get_sources(self, query: str, top_k: int = None) -> list:
        """
        Get just the source references for a query (without full text).
        Useful for displaying source citations to the user.
        
        Args:
            query: User's question
            top_k: Number of results
            
        Returns:
            List of source reference dicts
        """
        results = self.retrieve(query, top_k)
        
        sources = []
        seen = set()
        
        for result in results:
            source_key = f"{result['source']}_{result.get('page_number', '')}"
            if source_key not in seen:
                seen.add(source_key)
                sources.append({
                    'source': result['source'],
                    'page_number': result['page_number'],
                    'relevance': result['score'],
                })
        
        return sources
