"""
Text Processor Module
=====================
Handles text extraction and preprocessing from raw documents.

Preprocessing steps:
1. Unicode normalization
2. Whitespace cleanup (extra spaces, tabs, newlines)
3. Special character removal
4. Case normalization (optional)
"""

import re
import unicodedata


def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode characters to their standard form.
    Converts special quotes, dashes, etc. to ASCII equivalents.
    
    Args:
        text: Raw text string
        
    Returns:
        Unicode-normalized text
    """
    # Normalize to NFKD form (decomposes characters)
    text = unicodedata.normalize('NFKD', text)
    
    # Replace common Unicode characters with ASCII equivalents
    replacements = {
        '\u2018': "'", '\u2019': "'",  # Smart single quotes
        '\u201c': '"', '\u201d': '"',  # Smart double quotes
        '\u2013': '-', '\u2014': '-',  # En/Em dashes
        '\u2026': '...',               # Ellipsis
        '\u00a0': ' ',                 # Non-breaking space
        '\u200b': '',                  # Zero-width space
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    
    return text


def clean_whitespace(text: str) -> str:
    """
    Remove excessive whitespace while preserving paragraph structure.
    
    Args:
        text: Input text
        
    Returns:
        Text with normalized whitespace
    """
    # Replace tabs with spaces
    text = text.replace('\t', ' ')
    
    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)
    
    # Replace 3+ newlines with double newline (preserve paragraphs)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip whitespace from each line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    
    return text.strip()


def remove_special_characters(text: str, keep_punctuation: bool = True) -> str:
    """
    Remove unwanted special characters from text.
    
    Args:
        text: Input text
        keep_punctuation: If True, keeps standard punctuation marks
        
    Returns:
        Cleaned text
    """
    if keep_punctuation:
        # Keep letters, digits, common punctuation, and whitespace
        text = re.sub(r'[^\w\s.,!?;:\'"()\-\n/&@#%]', '', text)
    else:
        # Keep only letters, digits, and basic whitespace
        text = re.sub(r'[^\w\s]', '', text)
    
    return text


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline for raw document text.
    
    Pipeline:
    1. Unicode normalization
    2. Special character removal
    3. Whitespace cleanup
    
    Args:
        text: Raw text from document
        
    Returns:
        Clean, preprocessed text ready for chunking
    """
    if not text or not text.strip():
        return ""
    
    # Step 1: Normalize Unicode
    text = normalize_unicode(text)
    
    # Step 2: Remove unwanted special characters
    text = remove_special_characters(text, keep_punctuation=True)
    
    # Step 3: Clean whitespace
    text = clean_whitespace(text)
    
    return text


def extract_and_preprocess(documents: list) -> list:
    """
    Process a list of document dicts from the document loader.
    Applies preprocessing to the text content while preserving metadata.
    
    Args:
        documents: List of dicts with 'text' and 'metadata' keys
                   (output from document_loader.load_document())
        
    Returns:
        List of dicts with preprocessed 'text' and original 'metadata'
    """
    processed_docs = []
    
    for doc in documents:
        cleaned_text = preprocess_text(doc['text'])
        
        if cleaned_text:  # Only keep documents with actual content
            processed_docs.append({
                'text': cleaned_text,
                'metadata': {
                    **doc['metadata'],
                    'original_length': len(doc['text']),
                    'processed_length': len(cleaned_text),
                    'preprocessing_applied': True
                }
            })
    
    return processed_docs
