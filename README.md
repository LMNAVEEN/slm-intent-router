# SLM Intent Router — Hexaware GenAI Assistant

A fine-tuned Small Language Model (SLM) that classifies employee queries into one of four intent categories and dispatches them to the right tool — all inside a LangGraph agent with a Streamlit UI.

**[Model on Hugging Face →](https://huggingface.co/naveenllama007/qwen2.5-0.5b-intent-router)**

---

## What this is

An internal Hexaware-style GenAI assistant built as a portfolio/case-study project. The core idea: instead of sending every query to a large LLM, a tiny (0.5B) fine-tuned classifier routes each query to the right handler in ~110ms, achieving near-parity accuracy at a fraction of the cost.

### Key result

| | SLM Router | LLM Baseline (Groq llama-3.3-70b) |
|---|---|---|
| Accuracy | **95.3%** | 96.9% |
| Macro F1 | **95.2%** | — |
| Mean latency | **~110ms** | ~365ms |
| Parameters | **0.5B** | 70B |

The SLM is **3.3× faster** and **140× smaller** while sitting within 1.6 percentage points of a 70B LLM baseline on accuracy. The real claim is not "SLM beats LLM" — it's **near-parity accuracy at a fraction of latency and cost**, which is the defensible, production-relevant finding.

---

## Architecture

```
User query (Streamlit UI)
        │
        ▼
┌──────────────────────────────────────────┐
│  Router Node                             │
│  Qwen2.5-0.5B-Instruct (fine-tuned)     │
│  AutoModelForSequenceClassification      │
│  Single forward pass → argmax → label    │
└──────────┬───────────────────────────────┘
           │  conditional edge (LangGraph)
     ┌─────┼──────────────────────┐
     │     │                      │
     ▼     ▼           ▼          ▼
 code_  direct_    web_search  rag_tool
 tool   answer     (Tavily →   (FAISS +
 (Groq) (Groq)      Groq)      Groq)
     │     │           │          │
     └─────┴───────────┴──────────┘
                  │
                  ▼
         Final response → UI
```

### Four intent categories

| Label | Handler | What it does |
|---|---|---|
| `code_tool` | Groq llama-3.3-70b | Coding assistant (write / debug / explain / review) |
| `direct_answer` | Groq llama-3.3-70b | Answers directly from the LLM's knowledge |
| `web_search` | Tavily → Groq | Searches the web, synthesizes an answer with source citations |
| `rag_tool` | FAISS + Groq | Retrieves from a local Hexaware internal KB, synthesizes answer |

---

## Project structure

```
slm_finetuning/
├── app.py                  # Streamlit UI entry point
├── requirements.txt
├── .env.example            # Copy to .env and fill in your API keys
│
└── agent/
    ├── __init__.py
    ├── graph.py            # LangGraph StateGraph — wires router + 4 nodes
    ├── router.py           # Loads SLM from HF, runs single-pass classification
    ├── nodes.py            # Four downstream node functions
    ├── rag_store.py        # FAISS index over sample Hexaware KB docs
    └── mlflow_tracker.py   # Logs every query/route/latency to MLflow
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/LMNAVEEN/slm-intent-router.git
cd slm-intent-router
pip install -r requirements.txt
```

> **PyTorch note:** `requirements.txt` installs CPU PyTorch. For GPU, install the appropriate CUDA build from [pytorch.org](https://pytorch.org) first.

### 2. API keys

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

- **Groq** (free tier available): [console.groq.com](https://console.groq.com)
- **Tavily** (free tier available): [app.tavily.com](https://app.tavily.com)

### 3. Run the app

```bash
streamlit run app.py
```

The first launch downloads the SLM (~1GB) from Hugging Face and the sentence-transformer (~80MB) for the RAG index. Both are cached locally after the first run.

---

## How the router works

The router is `Qwen2.5-0.5B-Instruct` fine-tuned as a **4-class sequence classifier** (not a generative model). This was a deliberate design choice:

- **Single forward pass** — no generation loop, no output parsing
- **Deterministic** — argmax over 4 logits, no sampling
- **Fast** — ~110ms mean latency on CPU

Training details:
- **Data**: 581 train / 94 val / 127 test synthetic examples (generated via Groq Llama-3.3-70B), balanced across 4 classes. Includes a targeted augmentation round of 60 `web_search` examples after error analysis.
- **LoRA**: r=8, alpha=16, dropout=0.1 on `q_proj/k_proj/v_proj/o_proj`
- **Merged**: LoRA weights merged into base model before pushing — no PEFT adapter needed at inference

Per-class F1: `code_tool` 94.1% · `direct_answer` 94.3% · `rag_tool` 97.2% · `web_search` 95.1%

---

## MLflow tracking

Every query is logged to a local SQLite-backed MLflow experiment (`slm-intent-router`), recording:

- **Params**: query text, route label
- **Metrics**: router latency (ms), per-class softmax confidence
- **Tags**: route label (filterable)

To view the dashboard:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open [http://localhost:5000](http://localhost:5000).

---

## UI features

- **Route badge** — color-coded label showing which category the SLM picked
- **Latency metric** — router inference time in ms for that query
- **Final response** — output from the dispatched downstream node
- **Confidence breakdown** (expandable) — raw softmax probabilities across all 4 classes, so you can see the model's certainty

---

## Model card

Full training details, benchmark methodology, and limitations are documented in the [Hugging Face model card](https://huggingface.co/naveenllama007/qwen2.5-0.5b-intent-router).

---

## Tech stack

| Component | Library |
|---|---|
| Router model | `transformers` (AutoModelForSequenceClassification) |
| Fine-tuning | PEFT LoRA (done in Colab, model pre-merged on HF) |
| Agent orchestration | LangGraph |
| Downstream LLM | Groq API (llama-3.3-70b-versatile) |
| Web search | Tavily via `langchain-tavily` |
| RAG retrieval | FAISS + sentence-transformers (all-MiniLM-L6-v2) |
| UI | Streamlit |
| Experiment tracking | MLflow (SQLite backend) |
