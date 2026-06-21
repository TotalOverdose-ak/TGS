"""
Document Loader Module
======================
Handles ingestion of multiple file types:
- PDF (.pdf)
- DOCX (.docx)
- TXT (.txt)
- CSV (.csv)

Each loader returns a list of dictionaries containing:
- 'text': The extracted text content
- 'metadata': Source information (filename, page number, etc.)
"""

import os
import io
import PyPDF2
import docx
import pandas as pd


def load_pdf(file) -> list:
    """
    Extract text from a PDF file.
    
    Args:
        file: File-like object or file path
        
    Returns:
        List of dicts with 'text' and 'metadata' for each page
    """
    documents = []
    try:
        # Handle both file paths and uploaded file objects
        if isinstance(file, str):
            reader = PyPDF2.PdfReader(file)
            filename = os.path.basename(file)
        else:
            reader = PyPDF2.PdfReader(io.BytesIO(file.read()))
            filename = file.name
            file.seek(0)  # Reset file pointer after reading

        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():  # Only add non-empty pages
                documents.append({
                    'text': text.strip(),
                    'metadata': {
                        'source': filename,
                        'page_number': page_num + 1,
                        'file_type': 'pdf',
                        'total_pages': len(reader.pages)
                    }
                })
    except Exception as e:
        raise ValueError(f"Error reading PDF file: {str(e)}")
    
    return documents


def load_docx(file) -> list:
    """
    Extract text from a DOCX (Word) file.
    
    Args:
        file: File-like object or file path
        
    Returns:
        List of dicts with 'text' and 'metadata'
    """
    documents = []
    try:
        if isinstance(file, str):
            doc = docx.Document(file)
            filename = os.path.basename(file)
        else:
            doc = docx.Document(io.BytesIO(file.read()))
            filename = file.name
            file.seek(0)

        # Extract all paragraphs
        full_text = []
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())

        # Also extract text from tables if any
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    full_text.append(" | ".join(row_text))

        if full_text:
            combined_text = "\n".join(full_text)
            documents.append({
                'text': combined_text,
                'metadata': {
                    'source': filename,
                    'file_type': 'docx',
                    'total_paragraphs': len(doc.paragraphs)
                }
            })
    except Exception as e:
        raise ValueError(f"Error reading DOCX file: {str(e)}")
    
    return documents


def load_txt(file) -> list:
    """
    Extract text from a plain text (.txt) file.
    
    Args:
        file: File-like object or file path
        
    Returns:
        List of dicts with 'text' and 'metadata'
    """
    documents = []
    try:
        if isinstance(file, str):
            with open(file, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            filename = os.path.basename(file)
        else:
            text = file.read().decode('utf-8', errors='ignore')
            filename = file.name
            file.seek(0)

        if text.strip():
            documents.append({
                'text': text.strip(),
                'metadata': {
                    'source': filename,
                    'file_type': 'txt',
                    'char_count': len(text)
                }
            })
    except Exception as e:
        raise ValueError(f"Error reading TXT file: {str(e)}")
    
    return documents


def load_csv(file) -> list:
    """
    Extract text from a CSV file by converting rows to readable text.
    
    Args:
        file: File-like object or file path
        
    Returns:
        List of dicts with 'text' and 'metadata'
    """
    documents = []
    try:
        if isinstance(file, str):
            df = pd.read_csv(file)
            filename = os.path.basename(file)
        else:
            df = pd.read_csv(file)
            filename = file.name
            file.seek(0)

        # Convert each row to a readable text format
        columns = df.columns.tolist()
        text_parts = []
        
        # Add header info
        text_parts.append(f"CSV File with columns: {', '.join(columns)}")
        text_parts.append(f"Total rows: {len(df)}\n")
        
        # Convert each row to key-value text
        for idx, row in df.iterrows():
            row_text = " | ".join([f"{col}: {str(val)}" for col, val in row.items()])
            text_parts.append(f"Row {idx + 1}: {row_text}")

        combined_text = "\n".join(text_parts)
        
        if combined_text.strip():
            documents.append({
                'text': combined_text,
                'metadata': {
                    'source': filename,
                    'file_type': 'csv',
                    'total_rows': len(df),
                    'columns': columns
                }
            })
    except Exception as e:
        raise ValueError(f"Error reading CSV file: {str(e)}")
    
    return documents


def load_document(file) -> list:
    """
    Universal document loader - automatically detects file type 
    and routes to the appropriate loader.
    
    Supported formats: PDF, DOCX, TXT, CSV
    
    Args:
        file: File-like object (from Streamlit uploader) or file path string
        
    Returns:
        List of dicts with 'text' and 'metadata'
        
    Raises:
        ValueError: If file type is not supported
    """
    # Determine filename
    if isinstance(file, str):
        filename = file
    else:
        filename = file.name

    # Get file extension
    ext = os.path.splitext(filename)[1].lower()

    # Route to appropriate loader
    loaders = {
        '.pdf': load_pdf,
        '.docx': load_docx,
        '.txt': load_txt,
        '.csv': load_csv,
    }

    if ext not in loaders:
        supported = ", ".join(loaders.keys())
        raise ValueError(
            f"Unsupported file type: '{ext}'. "
            f"Supported formats: {supported}"
        )

    return loaders[ext](file)
