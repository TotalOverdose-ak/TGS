"""
RAG Project - Main Streamlit Application
=========================================
A Retrieval-Augmented Generation (RAG) system that allows users to:
1. Upload documents (PDF, DOCX, TXT, CSV)
2. Ask questions about the uploaded documents
3. Get AI-generated answers with source references

Built with: Streamlit, ChromaDB, Sentence-Transformers, Groq
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Import our RAG modules
from src.document_loader import load_document
from src.text_processor import extract_and_preprocess
from src.chunker import chunk_documents, get_chunking_stats
from src.embeddings import EmbeddingGenerator
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.llm import LLMGenerator

# Load environment variables
load_dotenv()

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="📄 RAG Document Q&A System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# Custom CSS for Professional Light Theme
# ============================================================
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: #f8fafc;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    
    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        background: #ffffff;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.5rem;
    }
    
    .main-header h1 {
        background: linear-gradient(135deg, #4F46E5, #7C3AED);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.3rem;
    }
    
    .main-header p {
        color: #64748b;
        font-size: 1rem;
    }
    
    /* Chat message styling */
    .chat-user {
        background: #f1f5f9;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        color: #0f172a;
    }
    
    .chat-assistant {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin: 0.5rem 0;
        color: #0f172a;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    
    /* Source reference cards */
    .source-card {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #4F46E5;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
        color: #334155;
    }
    
    /* Stats cards */
    .stat-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
    }
    
    .stat-card h3 {
        color: #4F46E5;
        font-size: 1.8rem;
        margin: 0;
    }
    
    .stat-card p {
        color: #64748b;
        font-size: 0.85rem;
        margin: 0;
    }
    
    /* Upload area */
    [data-testid="stFileUploader"] {
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        padding: 0.5rem;
        background: #f8fafc;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5, #7C3AED);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.3);
        color: white;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: #f8fafc;
        border-radius: 8px;
        color: #0f172a;
    }
    
    /* Success/info messages */
    .success-msg {
        background: #dcfce7;
        border: 1px solid #bbf7d0;
        border-radius: 8px;
        padding: 0.8rem;
        color: #166534;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Initialize Session State
# ============================================================
def init_session_state():
    """Initialize all session state variables."""
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'documents_processed' not in st.session_state:
        st.session_state.documents_processed = 0
    if 'total_chunks' not in st.session_state:
        st.session_state.total_chunks = 0
    if 'uploaded_files_list' not in st.session_state:
        st.session_state.uploaded_files_list = []
    if 'rag_initialized' not in st.session_state:
        st.session_state.rag_initialized = False
    if 'embedding_generator' not in st.session_state:
        st.session_state.embedding_generator = None
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = None
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'llm' not in st.session_state:
        st.session_state.llm = None

init_session_state()


# ============================================================
# Initialize RAG Components
# ============================================================
@st.cache_resource
def load_embedding_model():
    """Load the embedding model (cached to avoid reloading)."""
    return EmbeddingGenerator()


def initialize_rag_components(api_key: str):
    """Initialize all RAG pipeline components."""
    try:
        # Initialize embedding generator
        st.session_state.embedding_generator = load_embedding_model()
        
        # Initialize vector store
        db_path = os.path.join(os.path.dirname(__file__), "chroma_db")
        st.session_state.vector_store = VectorStore(db_path=db_path)
        
        # Initialize retriever
        st.session_state.retriever = Retriever(
            st.session_state.embedding_generator,
            st.session_state.vector_store,
            top_k=5
        )
        
        # Initialize LLM
        st.session_state.llm = LLMGenerator(api_key=api_key)
        
        st.session_state.rag_initialized = True
        return True
    except Exception as e:
        st.error(f"❌ Error initializing RAG system: {str(e)}")
        return False


# ============================================================
# Document Processing Pipeline
# ============================================================
def process_uploaded_file(uploaded_file):
    """
    Process a single uploaded file through the RAG pipeline:
    1. Load document
    2. Preprocess text
    3. Chunk text
    4. Generate embeddings
    5. Store in vector database
    """
    try:
        # Step 1: Load the document
        raw_docs = load_document(uploaded_file)
        if not raw_docs:
            return False, "No text could be extracted from this file."
        
        # Step 2: Preprocess text
        processed_docs = extract_and_preprocess(raw_docs)
        if not processed_docs:
            return False, "No usable text found after preprocessing."
        
        # Step 3: Chunk the text
        chunks = chunk_documents(processed_docs, chunk_size=500, chunk_overlap=100)
        if not chunks:
            return False, "Text chunking produced no results."
        
        # Step 4: Generate embeddings
        chunk_texts = [c['text'] for c in chunks]
        embeddings = st.session_state.embedding_generator.generate(
            chunk_texts, show_progress=False
        )
        
        # Step 5: Store in vector database
        num_added = st.session_state.vector_store.add_documents(chunks, embeddings)
        
        # Update stats
        st.session_state.documents_processed += 1
        st.session_state.total_chunks += num_added
        
        stats = get_chunking_stats(chunks)
        
        return True, {
            'chunks_created': num_added,
            'avg_chunk_size': round(stats['avg_chunk_size']),
            'filename': uploaded_file.name
        }
    
    except Exception as e:
        return False, f"Error processing file: {str(e)}"


# ============================================================
# Sidebar - Configuration & File Upload
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    # API Key input
    api_key = st.text_input(
        "🔑 Groq API Key",
        type="password",
        placeholder="Enter your API key...",
        help="Get a free key at https://console.groq.com/keys"
    )
    
    if api_key:
        if not st.session_state.rag_initialized:
            with st.spinner("🔄 Initializing RAG system..."):
                success = initialize_rag_components(api_key)
                if success:
                    st.success("✅ RAG system initialized!")
    else:
        st.info("👆 Enter your Groq API key to get started")
        st.markdown(
            "[🔗 Get Free API Key](https://console.groq.com/keys)",
            unsafe_allow_html=True
        )
    
    st.markdown("---")
    
    # File Upload Section
    st.markdown("## 📁 Upload Documents")
    st.caption("Supported: PDF, DOCX, TXT, CSV")
    
    uploaded_files = st.file_uploader(
        "Choose files to upload",
        type=['pdf', 'docx', 'txt', 'csv'],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )
    
    # Process uploaded files
    if uploaded_files and st.session_state.rag_initialized:
        # Check for new files that haven't been processed
        new_files = [
            f for f in uploaded_files 
            if f.name not in st.session_state.uploaded_files_list
        ]
        
        if new_files:
            if st.button("📥 Process Documents", use_container_width=True):
                for file in new_files:
                    with st.spinner(f"Processing {file.name}..."):
                        success, result = process_uploaded_file(file)
                        
                        if success:
                            st.session_state.uploaded_files_list.append(file.name)
                            st.success(
                                f"✅ **{result['filename']}** processed!\n"
                                f"   Created {result['chunks_created']} chunks"
                            )
                        else:
                            st.error(f"❌ {file.name}: {result}")
                
                st.rerun()
    
    # Show processed files
    if st.session_state.uploaded_files_list:
        st.markdown("---")
        st.markdown("### 📋 Processed Files")
        for fname in st.session_state.uploaded_files_list:
            st.markdown(f"✅ {fname}")
    
    # Database controls
    if st.session_state.rag_initialized and st.session_state.total_chunks > 0:
        st.markdown("---")
        st.markdown("### 🗄️ Database")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Documents", st.session_state.documents_processed)
        with col2:
            st.metric("Chunks", st.session_state.total_chunks)
        
        if st.button("🗑️ Clear Database", use_container_width=True):
            st.session_state.vector_store.clear_collection()
            st.session_state.documents_processed = 0
            st.session_state.total_chunks = 0
            st.session_state.uploaded_files_list = []
            st.session_state.chat_history = []
            st.rerun()


# ============================================================
# Main Content Area
# ============================================================

# Header
st.markdown("""
<div class="main-header">
    <h1>📄 RAG Document Q&A System</h1>
    <p>Upload documents and ask questions — AI will find answers from your files</p>
</div>
""", unsafe_allow_html=True)

# Show system status
if not st.session_state.rag_initialized:
    st.markdown("""
    ### 🚀 Getting Started
    
    1. **Enter your Groq API Key** in the sidebar  
       → Get a free key at [console.groq.com/keys](https://console.groq.com/keys)
    2. **Upload documents** (PDF, DOCX, TXT, or CSV)
    3. **Ask questions** about your documents
    
    The system will retrieve relevant information and generate accurate answers!
    """)
    
    # Architecture overview
    with st.expander("🏗️ System Architecture", expanded=False):
        st.markdown("""
        ```
        ┌─────────────────────────────────────────────────────────┐
        │                    RAG PIPELINE                         │
        │                                                         │
        │  📁 Document Upload                                     │
        │       ↓                                                 │
        │  📝 Text Extraction (PDF/DOCX/TXT/CSV)                 │
        │       ↓                                                 │
        │  🔧 Preprocessing (Unicode, Whitespace, Cleanup)        │
        │       ↓                                                 │
        │  ✂️  Chunking (RecursiveCharacterTextSplitter)           │
        │       ↓                                                 │
        │  🧮 Embedding Generation (all-MiniLM-L6-v2)            │
        │       ↓                                                 │
        │  💾 Vector Storage (ChromaDB)                           │
        │       ↓                                                 │
        │  🔍 Similarity Search (Cosine Similarity)               │
        │       ↓                                                 │
        │  🤖 Answer Generation (Groq Llama-3)                    │
        │       ↓                                                 │
        │  💬 Response with Source References                      │
        └─────────────────────────────────────────────────────────┘
        ```
        """)

elif st.session_state.total_chunks == 0:
    st.info("📁 **Upload some documents** using the sidebar to get started!")

else:
    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <h3>{st.session_state.documents_processed}</h3>
            <p>Documents Loaded</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <h3>{st.session_state.total_chunks}</h3>
            <p>Total Chunks</p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <h3>{len(st.session_state.chat_history) // 2}</h3>
            <p>Questions Asked</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("")

# ============================================================
# Chat Interface
# ============================================================
if st.session_state.rag_initialized and st.session_state.total_chunks > 0:
    
    # Display chat history
    for message in st.session_state.chat_history:
        role = message['role']
        content = message['content']
        
        if role == 'user':
            with st.chat_message("user", avatar="👤"):
                st.markdown(content)
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(content)
                
                # Show sources if available
                if 'sources' in message and message['sources']:
                    with st.expander("📚 Source References", expanded=False):
                        for src in message['sources']:
                            page_info = f", Page {src['page_number']}" if src['page_number'] != 'N/A' else ""
                            relevance_pct = f"{src['relevance']:.0%}"
                            st.markdown(
                                f"""<div class="source-card">
                                📄 <strong>{src['source']}</strong>{page_info} 
                                &nbsp;|&nbsp; Relevance: <strong>{relevance_pct}</strong>
                                </div>""",
                                unsafe_allow_html=True
                            )
    
    # Chat input
    user_query = st.chat_input("💬 Ask a question about your documents...")
    
    if user_query:
        # Add user message to history
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_query
        })
        
        # Display user message
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_query)
        
        # Generate response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🔍 Searching documents & generating answer..."):
                # Step 1: Retrieve relevant context
                context = st.session_state.retriever.retrieve_with_context(user_query)
                sources = st.session_state.retriever.get_sources(user_query)
                
                # Step 2: Generate answer using LLM
                answer = st.session_state.llm.generate_answer(user_query, context)
                
                # Display answer
                st.markdown(answer)
                
                # Display sources
                if sources:
                    with st.expander("📚 Source References", expanded=True):
                        for src in sources:
                            page_info = f", Page {src['page_number']}" if src['page_number'] != 'N/A' else ""
                            relevance_pct = f"{src['relevance']:.0%}"
                            st.markdown(
                                f"""<div class="source-card">
                                📄 <strong>{src['source']}</strong>{page_info} 
                                &nbsp;|&nbsp; Relevance: <strong>{relevance_pct}</strong>
                                </div>""",
                                unsafe_allow_html=True
                            )
        
        # Save assistant response to history
        st.session_state.chat_history.append({
            'role': 'assistant',
            'content': answer,
            'sources': sources
        })


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown(
    """<div style="text-align:center; color:#666; font-size:0.85rem;">
    Built with ❤️ using Streamlit, ChromaDB, Sentence-Transformers & Groq<br>
    RAG Project for Extraction of Data from Documents
    </div>""",
    unsafe_allow_html=True
)
