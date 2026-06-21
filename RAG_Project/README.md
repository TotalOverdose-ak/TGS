# 📄 RAG Project for Extraction of Data from Documents

A **Retrieval-Augmented Generation (RAG)** application that extracts information from various documents, indexes them, retrieves relevant information based on user queries, and generates accurate answers using a Large Language Model (LLM).

---

## 🎯 Project Overview

This system allows users to:
- **Upload documents** in multiple formats (PDF, DOCX, TXT, CSV)
- **Ask natural language questions** about the uploaded documents
- **Get AI-generated answers** with source references
- **View relevance scores** for each retrieved source

### Use Cases
- **Legal Document Analysis** — Search through contracts, agreements, and legal documents
- **Academic Research** — Query research papers and extract key findings
- **HR Policy Q&A** — Ask questions about company policies and handbooks
- **Data Analysis** — Extract insights from CSV data files
- **Technical Documentation** — Search through manuals and guides

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                       USER INTERFACE                        │
│              (Streamlit Web Application)                     │
│    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│    │ File Upload  │  │  Chat Input  │  │   Source      │    │
│    │   Sidebar    │  │  Interface   │  │  References   │    │
│    └──────┬───────┘  └──────┬───────┘  └──────────────┘    │
└───────────┼─────────────────┼──────────────────────────────┘
            │                 │
            ▼                 ▼
┌───────────────────┐  ┌───────────────────┐
│  INGESTION PIPELINE│  │  QUERY PIPELINE   │
│                   │  │                   │
│  📁 Document      │  │  💬 User Query    │
│     Loader        │  │       │           │
│       │           │  │       ▼           │
│       ▼           │  │  🧮 Query         │
│  📝 Text          │  │     Embedding     │
│     Extraction    │  │       │           │
│       │           │  │       ▼           │
│       ▼           │  │  🔍 Similarity    │
│  🔧 Preprocessing │  │     Search        │
│       │           │  │       │           │
│       ▼           │  │       ▼           │
│  ✂️  Text Chunking │  │  📋 Top-K         │
│       │           │  │     Retrieval     │
│       ▼           │  │       │           │
│  🧮 Embedding     │  │       ▼           │
│     Generation    │  │  🤖 LLM Answer   │
│       │           │  │     Generation    │
│       ▼           │  │       │           │
│  💾 Vector Store  │  │       ▼           │
│     (ChromaDB)    │  │  💬 Response +    │
│                   │  │     Sources       │
└───────────────────┘  └───────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **UI Framework** | Streamlit | Web-based user interface |
| **Document Parsing** | PyPDF2, python-docx, pandas | Multi-format document ingestion |
| **Text Processing** | Custom Python module | Preprocessing & cleaning |
| **Text Chunking** | LangChain TextSplitters | Recursive character splitting |
| **Embeddings** | Sentence-Transformers (all-MiniLM-L6-v2) | 384-dim vector embeddings |
| **Vector Database** | ChromaDB | Persistent similarity search |
| **LLM** | Groq (Llama-3-8B) | Answer generation |
| **Environment** | python-dotenv | Configuration management |

---

## 📦 Installation & Setup

### Prerequisites
- Python 3.9 or higher
- Groq API Key (free)

### Step 1: Clone/Download the Project
```bash
cd RAG_Project
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure API Key
1. Get a **free** Groq API key from: https://console.groq.com/keys
2. Create a `.env` file in the project root:
```bash
cp .env.example .env
```
3. Edit `.env` and add your API key:
```
GROQ_API_KEY=your_actual_api_key_here
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

---

## 📖 Usage Guide

### 1. Enter API Key
- Paste your Groq API key in the sidebar
- The system will initialize automatically

### 2. Upload Documents
- Click the file upload area in the sidebar
- Select one or more files (PDF, DOCX, TXT, CSV)
- Click **"Process Documents"** to index them

### 3. Ask Questions
- Type your question in the chat input at the bottom
- The system will:
  - Search for relevant document chunks
  - Generate an AI-powered answer
  - Show source references with relevance scores

### 4. View Sources
- Click **"Source References"** under any answer
- See which documents and pages the answer came from
- Check relevance scores for each source

---

## 📁 Project Structure

```
RAG_Project/
├── app.py                      # Main Streamlit application
├── src/
│   ├── __init__.py             # Package initializer
│   ├── document_loader.py      # Multi-format document ingestion
│   ├── text_processor.py       # Text extraction & preprocessing
│   ├── chunker.py              # Text chunking with overlap
│   ├── embeddings.py           # Sentence-transformer embeddings
│   ├── vector_store.py         # ChromaDB vector database
│   ├── retriever.py            # Similarity search & retrieval
│   └── llm.py                  # Groq LLM integration
├── data/                       # Sample test documents
│   ├── sample_ai.txt
│   ├── sample_data.csv
│   └── sample_ml.txt
├── chroma_db/                  # ChromaDB persistent storage (auto-created)
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
└── README.md                   # This file
```

---

## 🔧 Technical Details

### Document Ingestion (Q3)
- **PDF**: Extracts text page-by-page using PyPDF2
- **DOCX**: Extracts paragraphs and table content using python-docx
- **TXT**: Direct text reading with UTF-8 encoding
- **CSV**: Converts rows to readable text format using pandas

### Text Preprocessing (Q4)
- Unicode normalization (smart quotes, dashes, etc.)
- Whitespace cleanup (extra spaces, tabs, newlines)
- Special character filtering while preserving punctuation

### Text Chunking Strategy (Q5)
- **Method**: RecursiveCharacterTextSplitter
- **Chunk Size**: 500 characters
- **Overlap**: 100 characters
- **Separators**: Paragraphs → Sentences → Words (hierarchical)
- **Rationale**: Preserves semantic coherence; overlap prevents information loss at boundaries

### Embedding Generation (Q6)
- **Model**: all-MiniLM-L6-v2
- **Dimensions**: 384
- **Storage**: ChromaDB with cosine similarity metric
- **Why this model**: Excellent balance of speed and quality for semantic search

### Retrieval System (Q7)
- Cosine similarity-based search
- Returns Top-5 most relevant chunks
- Includes relevance scores and source references

### LLM Integration (Q8)
- **Model**: Groq (Llama-3-8b-8192)
- Context-aware prompting with retrieved chunks
- Grounded answers with source citations
- Error handling for API issues

---

## 📊 Testing

Sample documents are provided in the `data/` folder for testing:
1. `sample_ai.txt` — Article about Artificial Intelligence
2. `sample_data.csv` — Sample structured data
3. `sample_ml.txt` — Article about Machine Learning

### Test Queries
- "What is artificial intelligence?"
- "Explain the types of machine learning"
- "What data is in the CSV file?"

---

## 📄 License

This project is created as an internship pre-qualification assessment.

---

## 🙏 Acknowledgments

- **Streamlit** — For the amazing web framework
- **ChromaDB** — For the vector database
- **Sentence-Transformers** — For embedding models
- **Groq** — For the incredibly fast LLM API
- **LangChain** — For text splitting utilities
