
---

<p align="center">
  <img src="doc/ragmind-banner.svg" alt="RAGMind Banner" width="100%">
</p>

<div align="center">

**Multi-Agent RAG System for Academic Paper Q&A**

Upload academic papers, ask questions in natural language, get grounded answers with precise citations.

![Python](https://img.shields.io/badge/python-3.12-blue)
![React](https://img.shields.io/badge/react-18-61dafb)
![LangGraph](https://img.shields.io/badge/LangGraph-0.x-orange)
![Milvus](https://img.shields.io/badge/Milvus-2.x-00bfa5)
![License](https://img.shields.io/badge/license-MIT-green)

[Quick Start](#-quick-start) | [Features](#️-features) | [Architecture](#️-architecture) | [Retrieval Pipeline](#-retrieval-pipeline) | [API Reference](#%EF%B8%8F-api-reference)
</div>

> [!NOTE]
> Still undergoing continuous optimization and updates...

## What is RAGMind?

RAGMind (formerly ScholarRAG) is an end-to-end academic paper Q&A system. It parses PDFs with full structural awareness (sections, tables, figures), retrieves relevant passages via hybrid search, and generates cited answers through a multi-agent pipeline — all accessible through a clean chat interface.

**Key highlights:**

- Multi-agent query decomposition with parallel retrieval and self-reflection
- Hybrid BM25 + dense retrieval with cross-encoder reranking
- Structured PDF parsing preserving section hierarchy, tables, figures, formulas, and captions
- Smart OCR fallback: fast text extraction by default, OCR only when needed
- Query classification routing: experimental/method/background queries use targeted retrieval strategies
- Multimodal figure understanding: lazy VLM invocation for visual queries and insufficient answers
- Tool system: math calculation, datetime queries, job matching, and extensible scene routing
- Source-level citations with paper, section, and page references
- Multi-turn conversation with memory compression

## Who is this for?

This project is **beginner-friendly** and well-suited for anyone looking to learn and practice the full Agentic RAG workflow — from PDF ingestion, hybrid retrieval, to multi-agent orchestration with LangGraph. The codebase is modular, well-decoupled, and easy to follow, making it an ideal starting point for students and developers exploring RAG system design.

---

## Contents
- [🗞️ Features](#️-features)
- [📽️ Architecture](#️-architecture)
- [🔍 Retrieval Pipeline](#-retrieval-pipeline)
- [📁 Project Structure](#-project-structure)
- [📖 Quick Start](#-quick-start)
  - [Prerequisites](#prerequisites)
  - [Configuration](#configuration)
  - [Backend](#backend)
  - [Frontend](#frontend) 
  - [Use](#use)
- [⚙️ API Reference](#%EF%B8%8F-api-reference)
- [📊 Evaluation](#-evaluation)
- [🗝️ Tech Stack](#️-tech-stack)
  - [LLM Orchestration Layer]()
  - [Vector Database]()
  - [PDF Parsing]()
  - [Reranking]()
  - [VLM]()
  - [Backend]()
  - [State Persistence]()
  - [Frontend]()
  - [Tool System]()
  - [Evaluation System]()
  - [DevOps and Deployment]()
- [⚠️ Security Notice](#️-security-notice)
- [📝 License](#-license)
- [🎉 Key Contributors](#-key-contributors)
- [🎖️ Star History](#️-star-history)

---

## 🗞️ Features

| Category | Details |
|---|---|
| **Retrieval** | BM25 + dense embedding fusion (RRF), cross-encoder reranking, parent-child chunk expansion |
| **PDF Parsing** | Docling-based with section hierarchy, table linearization, formula extraction, figure/caption linking |
| **Smart OCR** | Fast text extraction by default; auto-fallback to full OCR when text density is too low |
| **Figure Extraction** | bbox-based figure image cropping saved per paper (pymupdf) |
| **Query Routing** | LLM classifies queries (experimental/method/background/general) and filters retrieval accordingly |
| **VLM Integration** | Lazy figure analysis: invoked for visual queries or when text answer is insufficient; descriptions cached |
| **Agent** | LangGraph multi-agent: query classification -> decomposition -> parallel sub-agents -> synthesis |
| **Tool System** | Scene-based tool routing (math, datetime, job matching) with structured LLM decision |
| **Reflection** | Sub-agents self-evaluate sufficiency, retry with refined queries or trigger VLM fallback |
| **Memory** | Sliding window + LLM summary compression for multi-turn context |
| **Streaming** | SSE real-time streamed responses |
| **Citations** | Auto-generated source references (paper, section, page) |
| **Evaluation** | Built-in RAGAS metrics: Faithfulness, Relevancy, Precision, Correctness |

---

## 📽️ Architecture

<div align="center">
  <img src="doc/architecture.svg" alt="System Architecture Diagram" width="100%">
</div>

---

## 🔍 Retrieval Pipeline

<div align="center">
  <img src="doc/retrieval-pipeline.svg" alt="Hybrid Retrieval Pipeline" width="100%">
</div>

The retrieval system implements a multi-stage hybrid search pipeline:

1. **Query Preprocessing**: Cache lookup (LRU + MD5), query classification (experiment/method/background/general), optional HyDE expansion
2. **Recall Phase**: Parallel BM25 sparse + Dense vector (BGE-small-en-v1.5, 768-dim) search → RRF fusion scoring
3. **Precision Phase**: CrossEncoder reranking (BAAI/bge-reranker-v2-m3) on top-40 candidates
4. **Post-Processing**: Parent chunk expansion, deduplication, section type filtering
5. **Output**: Top-K documents → LLM context grounding + citation extraction

---

## 📁 Project Structure

```
scholar-rag/
├── backend/                          # Python backend (FastAPI + LangGraph + RAG)
│   ├── app/                          # FastAPI application layer
│   │   ├── __init__.py
│   │   ├── main.py                   # FastAPI entry point: register routes, CORS, mount frontend static files
│   │   ├── dependencies.py           # App lifecycle: singleton init (LLM, Retriever, PDFParser, Checkpointer)
│   │   ├── store.py                  # SQLite session and file metadata storage
│   │   └── routers/                  # API routing modules
│   │       ├── chat.py               # POST /api/chat — SSE streaming (LangGraph → answer token by token)
│   │       ├── sessions.py           # Session CRUD: list, details, history, delete
│   │       ├── files.py              # PDF upload (SHA256 dedup, Docling parsing, Milvus indexing)
│   │       └── manage.py             # Collection management: clear Milvus + uploads; health check
│   │
│   ├── agent/                        # LangGraph multi-agent layer
│   │   ├── states.py                 # State defs: AgentState, SubAgentState, SubAnswer; custom merge functions
│   │   ├── graph.py                  # Graph assembly: main graph + sub-graph (retrieve→generate→reflect→retry)
│   │   ├── nodes.py                  # Node impls: classification, retrieval, generation, reflection, synthesis
│   │   ├── prompts.py                # All prompt templates: CLASSIFIER, ANALYZER, SYNTHESIZER, GENERATOR, etc.
│   │   ├── tools.py                  # Tool definitions: paper_retrieval tool with query_type routing
│   │   ├── checkpointer.py           # Checkpointer factory: memory / postgres (async context manager)
│   │   └── tool_system/              # Tool system module
│   │       ├── router.py             # Scene Router (LLM + Structured Output → SceneDecision)
│   │       ├── registry.py           # Tool registry: scene → tool mapping
│   │       ├── scenes.py             # Scene definitions: runtime, math, job_search
│   │       ├── executor.py           # Tool Executor: execute_tool() → dict{ok, error, data}
│   │       ├── schemas.py            # Pydantic schemas for tool input/output
│   │       ├── calculator_tools.py   # Calculator tool: arithmetic & expression evaluation
│   │       ├── runtime_tools.py      # Runtime tools: datetime queries
│   │       ├── company_tools.py      # Company info lookup tools
│   │       ├── job_tools.py          # Job matching tools: resume-JD scorer
│   │       ├── resume_tools.py       # Resume parsing & analysis tools
│   │       ├── answer.py             # Answer Formatter: deterministic / LLM fallback
│   │       └── tool_cards.py         # Tool card definitions for UI display
│   │
│   ├── rag/                          # RAG retrieval and parsing core
│   │   ├── models.py                 # Data models: PaperNode (node_id, paper_id, node_type, text, etc.)
│   │   ├── integration.py            # PDF parsing: Docling + OCR fallback + figure cropping + caption linking
│   │   ├── node_generator.py         # Node content factory: 6 generators (Paragraph/Table/Figure/etc.)
│   │   ├── retrieval.py              # Hybrid retriever: BM25+Dense + RRF + CrossEncoder + parent expansion
│   │   ├── factory.py                # Singleton factory: Embedding / Reranker / MilvusStore / VisionService
│   │   ├── citation.py               # Citation extraction: paper/section/page metadata from docs
│   │   ├── cache.py                  # Retrieval cache: LRU (OrderedDict) + MD5 key hashing
│   │   └── incremental.py            # Incremental updates: delete/update by paper_id
│   │
│   ├── eval/                         # Evaluation system
│   │   ├── eval_retrieval.py         # Retrieval eval: Recall@k, Precision@k, MRR, MAP
│   │   ├── eval_generation.py        # Generation eval: RAGAS (Faithfulness, Relevancy, etc.)
│   │   ├── mmdocir_adapter.py        # MMDocIR benchmark adapter
│   │   └── benchmark/                # Evaluation benchmark datasets
│   │
│   ├── test/                         # Tests
│   │   ├── test_agent.py             # End-to-end Agent test: multi-turn conversation
│   │   ├── test_retrieval.py         # Retrieval pipeline test: parse→chunk→index→multi-mode retrieval
│   │   ├── test_pdf_parser.py        # PDF parsing test
│   │   ├── test_vlm.py               # VLM service unit test
│   │   └── test_vlm_integration.py   # VLM integration test
│   │
│   ├── data/figures/                 # Extracted figure images (PyMuPDF 2x DPI cropping)
│   ├── uploads/                      # Uploaded PDF original files
│   ├── db/                           # SQLite database files
│   ├── log/                          # Runtime logs
│   ├── config.py                     # Environment variable config: Milvus / LLM / VLM / etc.
│   ├── requirements.txt              # Python dependencies
│   ├── Dockerfile                    # Backend container image
│   └── .env.example                  # Environment variable template
│
├── frontend/                         # React frontend (Vite + TailwindCSS)
│   ├── src/
│   │   ├── main.jsx                  # React entry point (StrictMode mount)
│   │   ├── App.jsx                   # Main layout: sessions/messages/panels state, SSE streaming
│   │   ├── api.js                    # API client: fetch + ReadableStream SSE, AbortController
│   │   ├── index.css                 # Global styles (TailwindCSS directives)
│   │   ├── theme/theme.js            # Theme configuration
│   │   ├── hooks/useAutoScroll.js    # Auto-scroll hook for chat messages
│   │   └── components/               # UI components
│   │       ├── Sidebar.jsx           # Session list, new conversation, delete
│   │       ├── ChatMessages.jsx      # Markdown rendering, collapsible citations
│   │       ├── ChatInput.jsx         # Adaptive textarea, Enter to send
│   │       ├── FileUpload.jsx        # Drag-and-drop PDF upload
│   │       ├── InlineFileUpload.jsx  # Inline resume/PDF attachment
│   │       ├── SettingsPanel.jsx     # File list, clear database
│   │       └── UploadStatusPanel.jsx # Upload progress feedback
│   │
│   ├── public/vite.svg               # Static assets
│   ├── index.html                    # HTML entry point
│   ├── vite.config.js                # Vite configuration
│   ├── tailwind.config.js            # TailwindCSS configuration
│   ├── postcss.config.js             # PostCSS configuration
│   ├── eslint.config.js              # ESLint 9 configuration
│   ├── nginx.conf                    # Nginx reverse proxy config
│   ├── package.json                  # Node.js dependencies
│   ├── Dockerfile                    # Frontend container (Nginx)
│   └── README.md                     # Frontend documentation
│
├── models/                           # Local model storage
│   ├── bge-small-en-v1.5/            # Embedding model (768-dim)
│   └── bge-reranker-v2-m3/           # CrossEncoder reranker model
│
├── doc/                              # Documentation resources
│   ├── ragrind-banner.svg            # Project banner
│   ├── architecture.svg              # System architecture diagram
│   ├── agent-workflow.svg            # LangGraph agent workflow diagram
│   └── retrieval-pipeline.svg        # Hybrid retrieval pipeline diagram
│
├── docker-compose.yml                # 4-service orchestration: backend + frontend + milvus + postgres
├── Makefile                          # Dev shortcuts: install / dev / build / docker-up / test / etc.
├── LICENSE                           # MIT open source license
└── README.md                         # Project documentation
```

---

## 📖 Quick Start

### Prerequisites

- `Python 3.12+`
- `Node.js 18+`
- [Milvus 2.x](https://milvus.io/docs/install_standalone-docker.md) running on `localhost:19530`
- `PostgreSQL` running (database is created automatically on first start)
- A vLLM / Ollama / OpenAI-compatible LLM endpoint


### Configuration

All settings via `backend/.env`:

```yaml
# Milvus Configuration
MILVUS_URI=http://localhost:19530      # Milvus connection URI
COLLECTION_NAME=papers                 # Collection name prefix

# Model Paths
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 # Embedding model path
RERANKER_MODEL=BAAI/bge-reranker-v2-m3 # Reranker model path

# Retrieval Parameters
FETCH_K=20                             # Candidates before reranking
TOP_K=5                                # Retrieved documents per query
RRF_K=60

# Cache Configuration
ENABLE_CACHE=true
CACHE_MAX_SIZE=1000

# LLM Configuration
LLM_BASE_URL=http://localhost:8848/v1  # LLM endpoint (OpenAI-compatible)
LLM_MODEL=GPT-4o-mini                  # Model name
LLM_API_KEY=empty
LLM_TEMPERATURE=0.1                    # Generation temperature
LLM_MAX_TOKENS=4096
MAX_RETRIES=0                          # Reflection retry limit

# VLM Configuration
VLM_ENABLED=true                       # Enable VLM for figure analysis
VLM_BASE_URL=http://localhost:8080/v1  # VLM endpoint (OpenAI-compatible, multimodal)
VLM_MODEL=Qwen3-vl-4B                  # VLM model name
VLM_API_KEY=empty                      # VLM API key

# Postgres (checkpointer + session store)
POSTGRES_URI=postgresql://postgres:postgres@localhost:5432/scholar_rag

# Upload
UPLOAD_DIR=./uploads
MAX_UPLOAD_SIZE_MB=50

# Server
HOST=0.0.0.0
PORT=8000
```

### Option 1: Docker (recommended)

```bash
cp backend/.env.example backend/.env   # edit with your model endpoints
docker-compose up -d
```

All services start automatically. Open http://localhost:8000

### Option 2: Makefile

Requires Milvus and Postgres running locally.

```bash
cp backend/.env.example backend/.env   # edit with your model endpoints
make install                            # install all dependencies
make start                              # build frontend + start backend at http://localhost:8000
```

For development (hot reload):

```bash
make dev                                # backend :8000 + frontend dev server :5173
```

### Use

1. Open http://localhost:8000 in your browser
2. Upload PDF papers via the upload panel
3. Ask questions — get cited answers in seconds

---

## ⚙️ API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat` | SSE streaming chat (`{query, session_id?}`) |
| `GET` | `/api/sessions` | List sessions |
| `GET` | `/api/sessions/:id/history` | Conversation history |
| `DELETE` | `/api/sessions/:id` | Delete session |
| `POST` | `/api/files/upload` | Upload PDFs (multipart) |
| `GET` | `/api/files` | List uploaded files |
| `DELETE` | `/api/files/:id` | Delete file + vectors |
| `DELETE` | `/api/collection` | Clear vector database |
| `GET` | `/api/health` | Health check |

---

## 📊 Evaluation

```bash
cd backend

# Retrieval: Recall@k, Precision@k, MRR, MAP
python eval/eval_retrieval.py

# Generation: RAGAS (Faithfulness, Relevancy, Precision, Correctness)
python eval/eval_generation.py
```

---

## 🗝️ Tech Stack

<details>
  <summary>1. LLM Orchestration Layer (click me)</summary>

The core agent workflow of the project is built with LangGraph (`backend/agent/graph.py`), adopting a multi-agent architecture:

**Main Graph Flow:**
```
START → summarize → classify → analyze → [sub_agent × N] → prepare_synthesis → END
```

- `summarize`: Compresses conversation history exceeding the window size (6 turns) into summaries, using `RemoveMessage` to clean up old messages and prevent context overflow.
- `classify`: Classifies user queries into four types via LLM structured output (`with_structured_output`): `experimental_result`, `method`, `background`, and `general`, used for downstream retrieval routing. Also detects `chitchat` and `tool` routes.
- `analyze`: Decomposes complex questions into multiple sub-queries (`QueryAnalysis`), dispatching them in parallel to multiple sub-agents via the `Send` mechanism.
- `prepare_synthesis`: Aggregates all sub-agent responses, remaps citation numbers, and constructs the final synthesis prompt.

**Sub-Agent Graph Flow (each sub-query runs independently):**
```
START → retrieve → generate → reflect → [retry | done]
                                ↑                |
                          prepare_retry ←--------┘
```

- The `reflect` node uses an LLM to judge whether the answer is sufficient (`ReflectionResult`). If insufficient, it generates supplementary queries and retries, up to `MAX_RETRIES` (default 2).
- The reflection stage also includes a VLM fallback mechanism: when the text answer is insufficient and the retrieved results contain figures/charts, it automatically triggers visual model analysis.

LangChain provides the underlying abstractions: `BaseChatModel`, `Document`, `HumanMessage/AIMessage/SystemMessage`, `RecursiveCharacterTextSplitter`, etc. LLM calls are made through `langchain-openai`'s `ChatOpenAI`, compatible with any OpenAI-format API (default configured for Ollama's `qwen3:32b`).

Structured output extensively uses Pydantic models (`QueryAnalysis`, `QueryClassification`, `ReflectionResult`) to ensure the LLM returns parseable structured data.

</details>

<details>
  <summary>2. Vector Database (click me)</summary>

Milvus is deployed via Docker Compose (`milvusdb/milvus:v2.4.0` standalone mode), using embedded etcd and local storage.

**Hybrid Retrieval Architecture (`backend/rag/retrieval.py`):**

- Uses the `langchain-milvus` integration; each collection simultaneously builds dense vector indexes and BM25 sparse indexes (`BM25BuiltInFunction`).
- Retrieval fuses results from both pathways via RRF (Reciprocal Rank Fusion), with `rrf_k` defaulting to 60.
- Supports metadata filtering: by `node_type` (table/figure/caption, etc.) and `section_path`.

**Parent-Child Chunking Strategy (`backend/rag/integration.py`):**

- Documents are split into parent chunks (complete semantic units) and child chunks (500-character slices with 50-character overlap).
- Special nodes such as tables, figures, headings, and captions are not further split and are directly used as child chunks.
- During retrieval, the system first searches the child collection; upon a hit, it traces back to the parent chunk via `chunk_parent_id` to obtain more complete context.
- The two collections are named `{collection_name}_children` and `{collection_name}_parents` respectively.

It also implements retrieval caching (`RetrievalCache`) and incremental updates (`IncrementalUpdater`).

</details>

<details>
  <summary>3. PDF Parsing (click me)</summary>

**Docling (`backend/rag/integration.py`):**

- Uses `DocumentConverter` to parse PDFs, automatically identifying document structure elements: `SectionHeaderItem`, `TextItem`, `ListItem`, `TableItem`, `PictureItem`, `FormulaItem`.
- Supports OCR fallback: if the initial parse yields too little text (total characters < 1000 or < 200 characters per page), OCR is automatically enabled for re-parsing.
- Parsed elements undergo filtering (removing headers, footers, and page numbers), reading order sorting (row-column grouping based on bbox coordinates), and section hierarchy tracking.

**Node Content Generation (`backend/rag/node_generator.py`):**

Uses a factory pattern to provide specialized content generators for 6 node types:
- `ParagraphGenerator`: Appends section path context
- `TableGenerator`: Linearizes tables into `Row N: header1=val1, header2=val2` format
- `FigureGenerator`: Combines caption and surrounding descriptive text
- `FormulaGenerator`: Appends section context
- `CaptionGenerator`, `SectionHeaderGenerator`

**PyMuPDF (`fitz`):**

- Used for figure/chart image cropping: crops figure regions from PDF pages based on bbox coordinates provided by Docling.
- Coordinate system conversion: Docling uses the PDF standard coordinate system (origin at bottom-left), while PyMuPDF uses the screen coordinate system (origin at top-left), converted via `fitz_y = page_height - docling_y`.
- Renders at 2x DPI, saves as PNG, stored in the `data/figures/{paper_id}/` directory.

</details>

<details>
  <summary>4. Reranking (click me)</summary>

- Uses `sentence-transformers`' `CrossEncoder` to load the `BAAI/bge-reranker-v2-m3` model.
- During retrieval, first fetches `fetch_k × 2` candidate documents, scores them with CrossEncoder, then takes the top `fetch_k`.
- The embedding model uses `HuggingFaceEmbeddings` (`langchain-huggingface`), defaulting to `BAAI/bge-small-en-v1.5`.
- Both services adopt the singleton pattern (`EmbeddingService`, `RerankerService`) to avoid redundant loading.

</details>

<details>
  <summary>5. VLM (click me)</summary>

**VisionService (`backend/rag/factory.py`):**

- Singleton pattern; accepts any `BaseChatModel` as the backend (default `qwen-vl` via Ollama).
- Encodes figure/chart images in base64 and sends them to the VLM via OpenAI-compatible multimodal message format.
- Analysis covers: chart type, key visual elements, main findings, and visible numerical values.

**Trigger Mechanism (Dual Path):**

1. Proactive trigger: When the query contains visual keywords ("show", "chart", "figure", etc.) and retrieved results contain figures, VLM descriptions are injected during the `generate` stage.
2. Fallback trigger: When the `reflect` stage determines the answer is insufficient, it checks for unanalyzed figures, triggers VLM supplementary analysis, and regenerates (processes up to 2 images to control cost).

VLM descriptions are appended to the document context with a `[Figure Analysis]` prefix for the LLM to reference when generating the final answer.

</details>

<details>
  <summary>6. Backend (click me)</summary>

**FastAPI (`backend/app/main.py`):**

- 4 router modules: `chat` (conversation), `sessions` (session management), `files` (file upload), `manage` (collection management).
- CORS fully open (development mode).
- Supports mounting frontend static files (`frontend/dist`) for single-port deployment.

**SSE Streaming Output (`backend/app/routers/chat.py`):**

- Uses `sse-starlette`'s `EventSourceResponse` to implement Server-Sent Events.
- Streaming event types: `session_id` → `status` → `sub_queries` → `answer` (token by token) → `citations` → `done`.
- During the synthesis stage, tokens are streamed via `llm.astream()` for real-time frontend rendering.
- After the answer is complete, conversation history is persisted to the checkpointer via `graph.aupdate_state()`.

**Uvicorn:** ASGI server with hot-reload support for development mode.

</details>

<details>
  <summary>7. State Persistence (click me)</summary>

- PostgreSQL 16 (Alpine) is deployed via Docker Compose for LangGraph conversation state persistence.
- Uses `langgraph-checkpoint-postgres`'s `AsyncPostgresSaver` for async checkpoint read/write.
- Also provides an in-memory checkpointer (`MemorySaver`) as a lightweight alternative.
- The database adapter uses `psycopg` v3 (with binary and pool support).

</details>

<details>
  <summary>8. Frontend (click me)</summary>

**React 18 (`frontend/src/`):**

- Pure functional components + Hooks architecture (`useState`, `useEffect`, `useRef`, `useCallback`).
- Component structure:
  - `App` — main layout, session/message/panel state management, SSE streaming reception
  - `Sidebar` — session list, new conversation, delete session
  - `ChatMessages` — Markdown rendering (react-markdown), collapsible citation list
  - `ChatInput` — adaptive height textarea, Enter to send
  - `FileUpload` — drag-and-drop PDF upload, progress feedback
  - `InlineFileUpload` — inline resume/PDF attachment upload
  - `UploadStatusPanel` — upload progress tracking panel
  - `SettingsPanel` — uploaded file list, clear database
- `hooks/useAutoScroll.js` — auto-scroll behavior for new messages
- `theme/theme.js` — centralized theme configuration
- `react-markdown` renders Markdown content in AI responses.
- `lucide-react` provides icons (Upload, Settings, ChevronLeft, etc.).

**SSE Client (`frontend/src/api.js`):**

- Uses native `fetch` + `ReadableStream` to manually parse SSE data streams.
- Supports `AbortController` to cancel in-progress requests.
- Event-driven: updates UI state based on the `type` field (session_id/answer/citations/done/error).

**Build Toolchain:**
- Vite 5: Dev server + production builds.
- TailwindCSS 3.4 + PostCSS + Autoprefixer: Style processing.
- ESLint 9 + eslint-plugin-react/react-hooks/react-refresh: Code quality.
- Production deployment via Nginx reverse proxy (`frontend/nginx.conf` + Dockerfile).

</details>

<details>
  <summary>9. Tool System (click me)</summary>

The Tool System (`backend/agent/tool_system/`) provides extensible scene-based tool routing:

**Architecture:**

- **Scene Router** (`router.py`): Uses LLM structured output to classify user intent into predefined scenes (runtime, math, job_search, company, resume).
- **Tool Registry** (`registry.py`): Maps scene names to available tools with schemas.
- **Tool Executor** (`executor.py`): Executes selected tools and returns structured `{ok, error, data}` results.
- **Answer Formatter** (`answer.py`): Formats tool results into natural language answers via `deterministic_answer()` with LLM fallback.

**Available Scenes:**
- `runtime` — date/time queries → `current_datetime()` with timezone support
- `math` — arithmetic and expression evaluation → `calculator()`
- `job_search` — resume-JD matching → `job_match_scorer()`
- `company` — company information lookup
- `resume` — resume parsing and analysis

All tools are Pydantic-validated and return structured data, composable with the main agent graph.

</details>

<details>
  <summary>10. Evaluation System (click me)</summary>

**RAGAS Generation Quality Evaluation (`backend/eval/eval_generation.py`):**

- Evaluation metrics: `Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `FactualCorrectness`.
- Uses `LangchainLLMWrapper` and `LangchainEmbeddingsWrapper` to adapt evaluators.
- End-to-end evaluation: runs the complete agent graph, collects answers and context, and outputs CSV reports.

**Custom Retrieval Evaluation (`backend/eval/eval_retrieval.py`):**

- Metrics: `Recall@k`, `Precision@k`, `MRR` (Mean Reciprocal Rank), `MAP` (Mean Average Precision).
- Directly evaluates the full retrieval pipeline: hybrid search + rerank + parent expansion.

**MMDocIR Adapter (`backend/eval/mmdocir_adapter.py`):**

- Adapter for the MMDocIR benchmark dataset for standardized evaluation.

</details>

<details>
  <summary>11. DevOps and Deployment (click me)</summary>

**Docker Compose (`docker-compose.yml`):**

4-service orchestration:
- `backend`: FastAPI application, starts after Milvus and Postgres health checks pass.
- `frontend`: Nginx serving build artifacts, mapped to port 5173.
- `milvus`: v2.4.0 standalone, embedded etcd, exposes 19530 (gRPC) and 9091 (health check).
- `postgres`: 16-alpine, persistent volume `postgres_data`.

**Makefile:** Provides shortcut commands: `install`, `dev` (starts both frontend and backend), `build`, `test` (pytest), `lint`, `clean`, etc.

**Environment Configuration:** Loads `.env` files via `python-dotenv`; all configuration items can be overridden through environment variables (`backend/config.py`).

**Model Storage:** Local model files are stored in `models/` directory for offline deployment and faster loading.

</details>

---

## ⚠️ Security Notice

RAGMind is designed as a **research and learning tool** and is intended to run in **trusted local or internal network environments**. It does not include production-grade security hardening out of the box. Please review the following before deployment:

### API & Authentication

- **No built-in authentication or authorization.** All API endpoints (chat, file upload, session history, collection management) are publicly accessible to anyone who can reach the server.
- **Session IDs are the only access boundary.** Anyone with a valid session ID can read its full conversation history or delete it.
- **Destructive endpoints are unprotected.** `DELETE /api/collection` will wipe the entire vector database without any confirmation or credential check.

### Credentials & Secrets

- **API keys and database credentials** (`LLM_API_KEY`, `VLM_API_KEY`, `POSTGRES_URI`) are stored in plaintext `.env` files. Never commit `.env` to version control.
- **Default credentials** in `.env.example` and `docker-compose.yml` (e.g., `postgres:postgres`) must be changed before any non-local deployment.
- There is **no secret rotation mechanism** — rotate keys and passwords manually on a regular basis.

### Network & Transport

- **All services communicate over plain HTTP** by default (FastAPI, Milvus, PostgreSQL, LLM/VLM endpoints). Configure TLS/HTTPS via a reverse proxy (e.g., Nginx) if the system is exposed beyond localhost.
- **CORS is fully open** (`allow_origins=["*"]`). Restrict allowed origins to your frontend domain in production.
- **Milvus and PostgreSQL** are exposed without network-level access controls by default. Use firewall rules or Docker network isolation to limit access.

> [!CAUTION]
> Do not expose RAGMind directly to the public internet without adding authentication, TLS, and proper access controls. It is safe for local development and trusted internal networks as-is.

---

## 📝 License

This project is open source and available under the [MIT License](./LICENSE).

---

## 🎉 Key Contributors

- [PangHu1020](https://github.com/PangHu1020)
- [curme-miller](https://github.com/curme-miller)

---

## 🎖️ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=PangHu1020/scholar-rag&type=Date)](https://www.star-history.com/#PangHu1020/scholar-rag&Date)
