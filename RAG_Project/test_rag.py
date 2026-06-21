import os
import sys
import io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# Ensure we can import from src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.document_loader import load_document
from src.text_processor import extract_and_preprocess
from src.chunker import chunk_documents
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm import LLMGenerator

def test_pipeline():
    file_path = os.path.join(os.path.dirname(__file__), "data", "sample_ai.txt")
    api_key = "your_api_key_here"
    
    try:
        print("1. Loading document...")
        docs = load_document(file_path)
        print(f"   -> Loaded {len(docs)} pages.")
        
        print("2. Preprocessing text...")
        processed_docs = extract_and_preprocess(docs)
        
        print("3. Chunking document...")
        chunks = chunk_documents(processed_docs, chunk_size=500, chunk_overlap=100)
        print(f"   -> Created {len(chunks)} chunks.")
        
        print("4. Generating embeddings...")
        embed_gen = EmbeddingGenerator()
        chunk_texts = [c['text'] for c in chunks]
        embeddings = embed_gen.generate(chunk_texts, show_progress=False)
        
        print("5. Storing in ChromaDB...")
        db_path = os.path.join(os.path.dirname(__file__), "test_db")
        vector_store = VectorStore(db_path=db_path)
        vector_store.clear_collection() # Fresh start
        vector_store.add_documents(chunks, embeddings)
        
        print("6. Initializing LLM and Retriever...")
        retriever = Retriever(embed_gen, vector_store, top_k=5)
        llm = LLMGenerator(api_key=api_key)
        
        query = "What is the main objective of this project assessment?"
        print(f"\n[QUERY]: {query}")
        
        print("   -> Fetching relevant context...")
        context = retriever.retrieve_with_context(query)
        
        print("   -> Generating answer from Groq...")
        answer = llm.generate_answer(query, context)
        
        print(f"\n[ANSWER]:\n{answer}")
        
        sources = retriever.get_sources(query)
        print("\n[SOURCES]:")
        for src in sources:
            print(f"   - {src['source']} (Page {src['page_number']}) | Relevance: {src['relevance']:.0%}")
            
    except Exception as e:
        print(f"\n[ERROR]: {str(e)}")

if __name__ == "__main__":
    test_pipeline()
