# AI Engineering — LLM Workflows, RAG & Agentic Systems

A modular collection of hands-on **AI Engineering** implementations built with **LangChain**, **LangGraph**, **ChromaDB**, **HuggingFace**, and **Groq / OpenAI-compatible LLMs**. Covers production-oriented patterns including grounded medical RAG, stateful LangGraph loops, multi-agent delegation, conversation memory management, and schema-enforced structured outputs.

---

## Modules Overview

| File | Pattern / System | Key Implementation Details |
|---|---|---|
| [`rag.py`](rag.py) | **Grounded Medical RAG Pipeline** | PDF ingestion (`symptoms.pdf`) with page metadata, token-aware chunking (`tiktoken`), deterministic **MD5 content hashing** for idempotent ChromaDB indexing (`hnsw:space: cosine`), normalized `all-MiniLM-L6-v2` embeddings, and citation-enforced (`[Source N]`) anti-hallucination prompting. |
| [`graph.py`](graph.py) | **Writer / Reviewer Self-Correction Loop** | Stateful **LangGraph** `StateGraph` (`TypedDict` state) with conditional routing between draft generation and strict scoring/critique until target quality (`score >= 9`) or max revision budget (`3`). |
| [`multi_agent.py`](multi_agent.py) | **Supervisor Multi-Agent Delegation** | Hierarchical orchestration where a main supervisor agent delegates domain-specific queries to specialized sub-agents wrapped as tools. |
| [`checkpointers.py`](checkpointers.py) | **Multi-Session Stateful Agent** | Session switching via LangGraph `thread_id` with `InMemorySaver` checkpointer and automatic `SummarizationMiddleware` (`max_tokens_before_summary=500`, `messages_to_keep=5`). |
| [`agent.py`](agent.py) | **Tool-Using Autonomous Agent** | Interactive CLI agent combining real-time web search (`TavilySearch`) and custom Python tool functions via `ChatGroq`. |
| [`chat_bot.py`](chat_bot.py) | **Streaming LLM Chatbot with Memory & Cost Tracking** | Token-by-token streaming over OpenAI-compatible Groq API, periodic conversation memory summarization, input/session token guardrails (`AutoTokenizer`), and real-time token/cost reporting. |
| [`prompt_template.py`](prompt_template.py) | **Structured Output Extraction** | Type-safe JSON schema extraction from unstructured text using **Pydantic** models and `with_structured_output(..., method="json_schema")`. |
| [`embedding.py`](embedding.py) | **Dense Semantic Search** | Local dense vector encoding and top-k cosine similarity retrieval using `sentence-transformers/all-MiniLM-L6-v2`. |
| [`sentiment_analysis.py`](sentiment_analysis.py) | **Zero-Shot NLI Sentiment Classification** | Local zero-shot text classification (`positive` / `negative` / `neutral`) using HuggingFace Transformers (`typeform/distilbert-base-uncased-mnli`). |

---

## Tech Stack

- **Orchestration & Agents:** LangChain, LangGraph (`StateGraph`, `InMemorySaver`, `SummarizationMiddleware`)
- **LLMs & Inference:** Groq API (`openai/gpt-oss-20b`), OpenAI Python SDK
- **Retrieval & Embeddings:** ChromaDB, Sentence-Transformers (`all-MiniLM-L6-v2`), HuggingFace Transformers, PyPDF, `tiktoken`
- **Tools & Validation:** Tavily Search, Pydantic v2, `python-dotenv`

---

## Getting Started

### 1. Clone & Install Dependencies
Make sure you have Python and [Pipenv](https://pipenv.pypa.io/) installed:

```bash
git clone https://github.com/Mrys80/Ai-Engineering.git
cd Ai-Engineering
pipenv install
pipenv shell
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your API keys (never commit `.env`):

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here   # Required only for agent.py
```

### 3. Run Any Workflow
```bash
# Grounded Medical RAG over symptoms.pdf
python rag.py

# LangGraph Writer / Evaluator revision loop
python graph.py

# Supervisor Multi-Agent delegation
python multi_agent.py

# Multi-session stateful agent with summarization checkpointer
python checkpointers.py

# Streaming chatbot with memory summarization & token tracking
python chat_bot.py
```

---

## Notes
- `rag.py` persists embeddings locally to `./chroma` and hashes chunks with MD5 to avoid duplicate insertions across re-runs.
- `embedding.py` and `sentiment_analysis.py` run fully locally via HuggingFace models without requiring external LLM API calls.
