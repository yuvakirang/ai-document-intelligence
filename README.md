# 📄 DocuMind AI — AI-Powered Document Intelligence

**Ask questions. Understand documents. Find answers faster.**

DocuMind AI is an AI-powered PDF question-answering application that helps people interact with their documents using **Retrieval-Augmented Generation (RAG)**.

Users can upload PDF documents, ask questions in natural language, retrieve relevant information, and receive answers grounded in their uploaded documents.

Built with Python, LangChain, Hugging Face, ChromaDB, Groq, and Streamlit.

---

## 🚀 Key Features

- **PDF Upload:** Upload and process multiple PDF documents.
- **Text Extraction:** Extract text and page information from PDFs.
- **Intelligent Chunking:** Split extracted content into smaller, searchable chunks.
- **Semantic Search:** Retrieve relevant passages using Hugging Face embeddings.
- **Vector Database:** Store and search document embeddings using ChromaDB.
- **Document-Based Q&A:** Ask natural-language questions about uploaded PDFs.
- **Two Response Modes:** Choose between Demo Mode and Live AI.
- **Source References:** View the PDF filename and page number associated with retrieved information.
- **Document Selection:** Search across all uploaded PDFs or select specific documents.
- **Document Management:** Add and remove PDFs.
- **Evidence Validation:** Apply local checks to reduce unsupported answers.
- **Chat Export:** Export conversation history.
- **Automated Testing:** Verify core functionality using pytest.

## 🧠 How It Works

DocuMind AI uses a Retrieval-Augmented Generation (RAG) pipeline.

### System Architecture

```text
       PDF DOCUMENT UPLOAD
                |
                v
        PDF TEXT EXTRACTION
                |
                v
          TEXT CHUNKING
                |
                v
       HUGGING FACE EMBEDDINGS
                |
                v
         CHROMA VECTOR DB
                |
                |
       USER ASKS A QUESTION
                |
                v
        QUESTION PROCESSING
                |
                v
       SEMANTIC RETRIEVAL
                |
                v
       RELEVANCE & EVIDENCE
            VALIDATION
                |
                v
       RETRIEVED PDF CONTEXT
                |
          +-----+-----+
          |           |
          v           v
       DEMO MODE    LIVE AI
          |           |
          |        GROQ LLM
          |           |
          +-----+-----+
                |
                v
        ANSWER WITH SOURCES
```

### RAG Pipeline

1. Upload a PDF document.
2. Extract text and page metadata.
3. Divide the extracted text into manageable chunks.
4. Generate embeddings using a Hugging Face sentence-transformer model.
5. Store the embeddings in ChromaDB.
6. Convert the user's question into a semantic search query.
7. Retrieve relevant document passages.
8. Rank and validate the retrieved evidence.
9. Display retrieved excerpts or generate an answer using the LLM.
10. Display relevant source references.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Streamlit | User interface |
| LangChain | RAG pipeline and LLM integration |
| Hugging Face | Text embedding generation |
| Sentence Transformers | Semantic representation of text |
| ChromaDB | Vector storage and retrieval |
| Groq | LLM inference for Live AI |
| Pytest | Automated testing |
| Git & GitHub | Version control |

### Embedding Model

`sentence-transformers/all-MiniLM-L6-v2`

### LLM Configuration

The application uses a Groq-hosted language model configured in the project.

The model can be changed through the LLM configuration.

## ⚡ Demo Mode vs Live AI

DocuMind AI provides two response modes.

| Feature | Demo Mode | Live AI |
|---|---|---|
| PDF retrieval | Yes | Yes |
| Semantic search | Yes | Yes |
| Local evidence validation | Yes | Yes |
| Displays PDF excerpts | Yes | Yes |
| AI-generated explanations | No | Yes |
| Groq API required | No | Yes |
| Uses Groq credits | No | Yes |

**Demo Mode**

- Retrieves relevant passages from uploaded PDFs.
- Displays original document excerpts.
- Does not make an LLM API request.
- Useful for testing document retrieval without consuming Groq credits.

**Live AI**

- Retrieves relevant PDF passages.
- Sends the retrieved context to the configured Groq language model.
- Generates easy-to-understand explanations based on the supplied document context.
- Includes document source information when available.

**Important:** Answers are intended to remain grounded in the uploaded documents. If sufficient supporting information cannot be found, the application should communicate that limitation instead of inventing an answer.

## 📁 Project Structure

```text
ai-document-intelligence/
│
├── assets/
│   └── style.css
│
├── data/
│   ├── uploads/
│   └── chroma_db/
│
├── src/
│   └── document_intelligence/
│       ├── __init__.py
│       ├── chunker.py
│       ├── embeddings.py
│       ├── llm.py
│       ├── loader.py
│       ├── vector_store.py
│       └── rag_pipeline.py
│
├── tests/
│   ├── test_answer_generation.py
│   ├── test_chunker.py
│   ├── test_embeddings.py
│   ├── test_llm.py
│   ├── test_loader.py
│   ├── test_rag_pipeline.py
│   └── test_vector_store.py
│
├── .env.example
├── .gitignore
├── app.py
├── requirements.txt
└── README.md
```

*Note: The `data/` directories are used for application data and may be created when the application runs. They are not necessarily tracked in Git.*

## 💻 Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Internet connection for downloading embedding models and accessing the Groq API in Live AI mode

### 1. Clone the Repository

```bash
git clone https://github.com/yuvakirang/ai-document-intelligence.git
```

### 2. Navigate to the Project

```bash
cd ai-document-intelligence
```

### 3. Create a Virtual Environment

Windows:

```powershell
python -m venv venv
```

### 4. Activate the Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root.

Use `.env.example` as a reference.

Add your Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Keep your actual `.env` file private. Never commit API keys or other secrets to GitHub.

### 7. Run the Application

```powershell
streamlit run app.py
```

Streamlit will provide a local URL in the terminal. Open that URL in your browser.

## 🧪 Running Tests

The project uses pytest for automated testing.

Activate your virtual environment and run:

```powershell
python -m pytest -q
```

### Latest Test Result

```text
45 passed in 1.85s
```

This is the latest recorded unit-test result. Tests use mocks where appropriate, so passing unit tests do not by themselves establish that every external service or full end-to-end workflow has been tested.

## 🔐 Environment and API Security

- Store API keys in `.env`.
- Keep `.env` excluded from Git.
- Use `.env.example` to document required environment variables.
- Do not hardcode API keys in source files.
- Demo Mode does not require a Groq API request.

## 📸 Application Screenshots

### 1. Dashboard

The main workspace displays document statistics, workspace status, and recently processed PDFs.

![DocuMind AI Dashboard](assets/Screenshots/Dashboard.png)

### 2. My Documents

Manage uploaded PDF documents and organize your searchable document library.

![DocuMind AI My Documents](assets/Screenshots/My%20Documents.png)

### 3. AI Assistant

Ask questions about uploaded documents and explore document-based answers with source references.

![DocuMind AI Assistant](assets/Screenshots/Assistance.png)

## 🎯 Project Goals

This project explores practical applications of:

- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- Semantic search
- Text embeddings
- Vector databases
- Context-grounded question answering
- AI application development

DocuMind AI is designed to be useful for students, professionals, researchers, and anyone who needs to understand information in PDF documents more efficiently.

## 🔮 Future Improvements

- Improve retrieval accuracy and contextual relevance.
- Support additional document formats.
- Improve answer quality and evidence validation.
- Add conversation memory.
- Introduce advanced document comparison.
- Add document summarization.
- Improve deployment and scalability.
- Add more automated integration tests.

## 👨‍💻 Author

**Yuva Kiran**

GitHub: [@yuvakirang](https://github.com/yuvakirang)

Project Repository: [AI Document Intelligence](https://github.com/yuvakirang/ai-document-intelligence)

---

⭐ If you find this project interesting, consider giving the repository a star.

**Built with Python, RAG, and Generative AI.**