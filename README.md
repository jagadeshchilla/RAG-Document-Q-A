
## RAG Document & Q&A (Streamlit)

An interactive Retrieval-Augmented Generation (RAG) app that lets you ask questions over local research papers (PDFs) using modern LLMs and dense vector search. The app builds a FAISS vector index from PDFs in `research_papers`, retrieves the most relevant chunks, and answers using a Groq-hosted Llama 3.1 model.

### What this project is used for
- **Answer questions from your PDFs**: Upload research papers to `research_papers` and query them conversationally.
- **Rapid literature review**: Surface the most relevant passages with citations-like context display.
- **Local-first vector search**: Documents are embedded locally and stored in a FAISS index for fast retrieval.

### Key methods and components used
- **LLM**: `ChatGroq` with model `llama-3.1-8b-instant` for high-quality, low-latency responses.
- **Embeddings**: `OpenAIEmbeddings` to create dense vector representations of document chunks.
- **Chunking**: `RecursiveCharacterTextSplitter` with chunk_size 1000 and overlap 200 to preserve context across chunks.
- **Vector store**: `FAISS` for fast approximate nearest neighbor search.
- **Retrieval + Synthesis**: `create_retrieval_chain` + `create_stuff_documents_chain` to fetch top passages and synthesize an answer via a prompt.
- **Data loading**: `PyPDFDirectoryLoader` to read all PDFs under `research_papers`.
- **UI**: Streamlit chat interface with a dedicated "Document Embedding" action before Q&A.

### Project structure
- `app.py`: Streamlit app with RAG pipeline and UI.
- `research_papers/`: Put your PDF files here (example PDFs included).
- `requirements.txt`: Python dependencies.
- `.env`: API keys (`OPENAI_API_KEY` or `OPEN_API_KEY`, and `GROQ_API_KEY`).

### Setup
1. Create and activate a Python 3.10+ environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables in `.env` (either key name for OpenAI works):
   ```bash
   OPENAI_API_KEY=your_openai_key
   # or
   OPEN_API_KEY=your_openai_key
   GROQ_API_KEY=your_groq_key
   ```
4. Place your PDFs in the `research_papers` folder.

### Run
```bash
streamlit run app.py
```

In the app:
- Click the "Document Embedding" button once to build the vector index.
- Ask questions in the chat input. If you forget to embed first, the app will remind you.
- Expand "Document similarity search" to review the retrieved passages.

### How it works (RAG flow)
```mermaid
flowchart TD
    A[PDFs in research_papers/] --> B[Load with PyPDFDirectoryLoader]
    B --> C[Split with RecursiveCharacterTextSplitter\nsize=1000, overlap=200]
    C --> D[Embed with OpenAIEmbeddings]
    D --> E[FAISS Vector Store]
    F[User Question] --> G[Retriever: Similarity Search]
    E --> G
    G --> H[Stuff Documents into Prompt]
    H --> I[ChatGroq Llama 3.1 8B Instant]
    I --> J[Final Answer + Context]
```

### Interaction sequence
```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit App
    participant VS as FAISS Store
    participant LLM as ChatGroq (Llama 3.1 8B)

    U->>S: Click "Document Embedding"
    S->>S: Load PDFs, split, embed
    S->>VS: Build FAISS index
    U->>S: Ask a question
    S->>VS: Retrieve top-k relevant chunks
    S->>LLM: Prompt with context (stuff chain)
    LLM-->>S: Synthesized answer
    S-->>U: Answer + optional retrieved context
```

### Prompting approach
The app uses a concise system prompt to constrain the model to the provided context only:

```text
Answer the question based only on the provided context only.
Please provide the most accurate response based on the question.
<context>
{context}
</context>
Question: {input}
```

### Configuration details
- **LLM**: `ChatGroq(model_name="llama-3.1-8b-instant")`
- **Chunking**: `chunk_size=1000`, `chunk_overlap=200`
- **Embedding model**: `OpenAIEmbeddings()`
- **Latency logging**: Basic `time.process_time()` measurement around retrieval and generation.

### Tips
- If you change or add PDFs, click "Document Embedding" again to rebuild the index.
- Ensure at least one of `OPENAI_API_KEY` or `OPEN_API_KEY` is set; the code supports both.
- If you see a warning to embed first, run the embedding step before asking.

### Troubleshooting
- **No answer returned**: Verify API keys in `.env` and restart the app.
- **Embedding errors**: Confirm your OpenAI key is valid and you have access to embeddings.
- **Slow responses**: Large PDFs can increase indexing time; try fewer files first.

