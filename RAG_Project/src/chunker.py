"""
Text Chunking Module
====================
Implements text chunking strategy using RecursiveCharacterTextSplitter.

Strategy: Recursive Character Text Splitting
- Splits text at natural boundaries (paragraphs, sentences, words)
- Uses overlapping chunks to preserve context across boundaries
- Configurable chunk size and overlap

Why this approach?
- Preserves semantic coherence within chunks
- Overlap ensures no information is lost at chunk boundaries
- Recursive splitting tries larger delimiters first (\n\n > \n > . > space)
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


# Default chunking configuration
DEFAULT_CHUNK_SIZE = 500       # Characters per chunk
DEFAULT_CHUNK_OVERLAP = 100    # Overlap between consecutive chunks
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", ", ", " ", ""]


def create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    separators: list = None
) -> RecursiveCharacterTextSplitter:
    """
    Create a configured text splitter instance.
    
    Args:
        chunk_size: Maximum number of characters per chunk
        chunk_overlap: Number of overlapping characters between chunks
        separators: List of separators to split on (in priority order)
        
    Returns:
        Configured RecursiveCharacterTextSplitter instance
    """
    if separators is None:
        separators = DEFAULT_SEPARATORS
    
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
        is_separator_regex=False,
    )


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, 
               chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> list:
    """
    Split a single text string into overlapping chunks.
    
    Args:
        text: The text to split
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlapping characters between chunks
        
    Returns:
        List of text chunk strings
    """
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_text(text)
    return chunks


def chunk_documents(documents: list, chunk_size: int = DEFAULT_CHUNK_SIZE,
                    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP) -> list:
    """
    Split a list of preprocessed documents into chunks with metadata.
    
    This is the main function to use in the RAG pipeline.
    Takes output from text_processor.extract_and_preprocess() and
    returns chunks ready for embedding.
    
    Args:
        documents: List of dicts with 'text' and 'metadata' keys
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlapping characters between chunks
        
    Returns:
        List of dicts, each containing:
        - 'text': The chunk text
        - 'metadata': Original metadata + chunk_id, chunk_index, total_chunks
    """
    splitter = create_text_splitter(chunk_size, chunk_overlap)
    all_chunks = []
    global_chunk_id = 0
    
    for doc in documents:
        text = doc['text']
        metadata = doc['metadata']
        
        # Split the document text into chunks
        chunks = splitter.split_text(text)
        
        for i, chunk in enumerate(chunks):
            chunk_doc = {
                'text': chunk,
                'metadata': {
                    **metadata,
                    'chunk_id': global_chunk_id,
                    'chunk_index': i,
                    'total_chunks': len(chunks),
                    'chunk_size': len(chunk),
                }
            }
            all_chunks.append(chunk_doc)
            global_chunk_id += 1
    
    return all_chunks


def get_chunking_stats(chunks: list) -> dict:
    """
    Get statistics about the chunking results.
    Useful for debugging and reporting.
    
    Args:
        chunks: List of chunk dicts from chunk_documents()
        
    Returns:
        Dictionary with chunking statistics
    """
    if not chunks:
        return {'total_chunks': 0}
    
    sizes = [len(c['text']) for c in chunks]
    sources = set(c['metadata'].get('source', 'unknown') for c in chunks)
    
    return {
        'total_chunks': len(chunks),
        'avg_chunk_size': sum(sizes) / len(sizes),
        'min_chunk_size': min(sizes),
        'max_chunk_size': max(sizes),
        'total_characters': sum(sizes),
        'unique_sources': len(sources),
        'source_files': list(sources),
    }
