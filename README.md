# Domain-Specific Advanced Multi-Document RAG AI Assistant

This is an industry-level, production-grade **Advanced Multi-Document Retrieval-Augmented Generation (RAG) AI Assistant** specialized as an **Artificial Intelligence and Machine Learning Research Assistant**. It is engineered in Python using LangChain, FAISS, Sentence Transformers, and Streamlit, offering end-to-end evaluation metrics and a visual analytics dashboard.

---

## 🏗️ Core RAG Pipeline Architecture

```
User Query ──► [Memory Context Rewriter] ──► [Multi-Query Expansion] (Q1, Q2, Q3)
                                                        │
                                ┌───────────────────────┴───────────────────────┐
                                ▼                       ▼                       ▼
                           [FAISS Search]          [FAISS Search]          [FAISS Search]
                                │                       │                       │
                                └───────────────────────┬───────────────────────┘
                                                        ▼
                                           [Deduplicate & Rank (Cosine)]
                                                        │
                                                        ▼
                                           [Context-Filtered Chunks]
                                                        │
                                                        ▼
                                           [LLM Content Generator]
                                                        │
                                                        ▼
                                           [Auditor & Evaluator Engine] ──► Dashboard Analytics
```

### 1. Ingestion & Preprocessing (`utils/doc_loader.py` & `utils/text_splitter.py`)
- **Multi-Format Processing**: Supports `.pdf` (using `pypdf`), `.docx` (using `docx2txt`), and `.txt` files dynamically. Skips corrupted or empty files safely with try-except recovery.
- **Recursive Chunking**: Splits documents into standard logical units of `1000` characters with `200` characters overlap. Captures granular metadata (source filename, absolute file path, page number, character length, and chunk index).

### 2. Neural Vector Space (`models/embedder.py` & `utils/vector_store.py`)
- **Sentence Embeddings**: Embeds chunks using the local HuggingFace `sentence-transformers/all-MiniLM-L6-v2` model, yielding fast, 384-dimensional semantic dense vectors.
- **Embedding Cache**: Caches generated embedding arrays locally in a pickle format (`data/embeddings_cache/cache.pkl`), minimizing computation during repeated indexing.
- **FAISS Vector Engine**: Serializes the indexing structure to `/vectorstore` for fast disk loads, utilizing cosine similarity queries with score thresholds.

### 3. Advanced Retrieval (`utils/retriever.py`)
- **Conversational Query Rewriting**: If chat history is active, uses the LLM to rewrite contextual questions into standalone search queries.
- **Multi-Query Expansion**: Rewrites a search query into 3 distinct semantic variations to query the FAISS index simultaneously, merging, ranking, and deduplicating results to fetch all relevant aspects.
- **Confidence Normalization**: Converts FAISS L2 distance into a normalised similarity confidence score: $\text{Confidence} = \max\left(0, 1 - \frac{\text{L2\_Distance}}{2}\right)$.

### 4. Grounded Generation (`models/llm_manager.py`)
- **API Multiplexing**: Connects dynamically to **Gemini API** (using `google-generativeai`), **OpenAI API**, or **Groq API**.
- **Hallucination Prevention**: Enforces strict system instructions requiring the model to answer *only* based on retrieved contexts and state "I don't know" if not present, including direct file citation brackets.

---

## 📊 Evaluation & Benchmarking System (`evaluation/evaluator.py`)

The assistant implements a double-sided benchmark suite running a standard **20-query test set** (mapping to ground truth documents and reference answers) to evaluate:

### A. Retrieval Accuracy
1. **Precision@K**: The percentage of retrieved chunks that are relevant to the query's ground truth document:
   $$\text{Precision@K} = \frac{\text{Count}(\text{Retrieved Chunks matching Ground Truth Doc})}{K}$$
2. **Recall@K**: Indicates whether the target document was successfully hit at least once in the retrieved chunks:
   $$\text{Recall@K} = \begin{cases} 1.0 & \text{if relevant chunk count} \ge 1 \\ 0.0 & \text{otherwise} \end{cases}$$
3. **Mean Reciprocal Rank (MRR)**: Measures where the first relevant chunk appears in the ranked retrieval list:
   $$\text{MRR} = \frac{1}{\text{Rank of First Match}}$$

### B. Answer Quality
1. **Faithfulness**: LLM-as-a-judge prompt that cross-checks the generated answer against the retrieved context to count and flag unsupported claims. (Falls back to semantic embedding similarity against context if offline).
2. **Relevancy**: Evaluates whether the generated answer directly addresses the user query.
3. **Context Precision**: Weights retrieved chunks based on their ranks, rewarding systems that place relevant documents at the top:
   $$\text{Context Precision} = \frac{\sum_{i=1}^K (\text{Precision@}i \times \text{Is\_Relevant}(i))}{\text{Total Relevant Chunks}}$$
4. **Answer Semantic Similarity**: Calculates the cosine similarity of local Sentence-Transformer embeddings between the generated answer and a predefined high-quality reference answer:
   $$\text{Similarity} = \frac{\vec{A} \cdot \vec{B}}{\|\vec{A}\| \|\vec{B}\|}$$

---

## 📁 Project Folder Structure

```
project_root/
├── app.py                       # Streamlit Application Entrypoint
├── requirements.txt             # Project Python Dependencies
├── README.md                    # System Documentation & Guide
├── documents/                   # Folder holding PDF/TXT/DOCX source files
├── vectorstore/                 # Serialized FAISS Database Index
├── evaluation/
│   ├── __init__.py
│   └── evaluator.py             # Evaluation Metric Calculations (Precision, Recall, MRR, etc.)
├── models/
│   ├── __init__.py
│   ├── embedder.py              # sentence-transformers/all-MiniLM-L6-v2 Wrapper & Cache
│   └── llm_manager.py           # Gemini, OpenAI, & Groq API Integrations
├── utils/
│   ├── __init__.py
│   ├── doc_loader.py            # PDF/DOCX/TXT Ingestion & Error Recovery
│   ├── text_splitter.py         # Recursive text splitting & index tracking
│   ├── vector_store.py          # FAISS serialization and query handlers
│   ├── retriever.py             # Multi-query expansion & rewriter
│   ├── memory.py                # Conversational history & CSV metrics logging
│   ├── visualizer.py            # Interactive Plotly & static Matplotlib plotting
│   └── reporter.py              # ReportLab Academic PDF Report compiler
└── data/
    ├── __init__.py
    ├── sample_queries.py        # 20 QA Test Pairs & Reference answers
    └── synthetic_docs.py        # 50 Academic Paper Synthetic Generator
```

---

## 🚀 Installation & Local Startup

### 1. Prerequisites
- Python 3.9 or higher installed.
- A Gemini API Key, OpenAI API Key, or Groq API Key.

### 2. Setup Env
Configure your environment keys inside a `.env` file at the root:
```env
GEMINI_API_KEY="your-gemini-key"
OPENAI_API_KEY="your-openai-key"
GROQ_API_KEY="your-groq-key"
```

### 3. Install Dependencies
Run the command below in your terminal to install all libraries:
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Dashboard
Launch the application locally:
```bash
streamlit run app.py
```
This opens the browser interface automatically at `http://localhost:8501`.

---

## 🎓 Viva Review Questions & Answers

### Q1: Why is a Local Embedding Cache used in `models/embedder.py`?
Generating embeddings for large document corpora is computationally expensive. By hashing text segments and caching their computed float vector matrices inside `data/embeddings_cache/cache.pkl`, we can bypass Sentence-Transformer encoding for duplicate or unchanged texts, speeding up database indexing by over 90% during rebuild operations.

### Q2: What is Multi-Query Expansion, and how does it improve retrieval?
In standard RAG, the query is embedded as-is. If the user uses synonyms or different wording, retrieval fails. Multi-Query Expansion generates 3 distinct variations of the user query, searches all 3 queries against the index, and deduplicates the results. This captures different angles of the scientific topic and improves Recall@K scores.

### Q3: How do we translate FAISS distance to a 0-1 Confidence score?
FAISS index matches return L2 (Euclidean) distance, where smaller values indicate higher similarity. For L2-normalized embeddings, the distance scales from 0 to 2. We translate distance to a normalized 0-1 similarity score using:
$$\text{Confidence} = 1.0 - \frac{\text{L2\_Distance}}{2.0}$$
This allows displaying a percentage-based confidence level to the user.

### Q4: How are Faithfulness and Relevancy measured?
We use LLM-as-a-judge. For Faithfulness, we pass the generated answer and retrieved context to an LLM prompt, asking it to verify if all claims in the answer are supported by the context. If the LLM is unavailable, we compute the semantic cosine similarity between the answer sentence embeddings and the context chunks as a proxy score.
