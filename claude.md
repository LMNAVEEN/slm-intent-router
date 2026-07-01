# Project: SLM Intent Router for a GenAI Agent

## What this project is

A fine-tuned small language model (SLM) that classifies user queries into one
of 4 categories, used as the routing node in a multi-tool LangGraph agent.
The full pipeline: synthetic data generation -> dedup/cleaning -> LoRA
fine-tuning of Qwen2.5-0.5B -> benchmarking vs an LLM baseline -> pushed to
Hugging Face -> (NOW BUILDING) wiring into a LangGraph agent.

**Persona:** an internal Hexaware-style GenAI assistant for employees.

## Current status: Phases 1-5 complete. Building Phase 6 now.

### What's already done (do not redo these):

1. **Data**: 581 train / 94 val / 127 test synthetic examples, 4 balanced
   categories. Generated via Groq (Llama-3.3-70B), deduplicated (exact-hash +
   TF-IDF near-duplicate removal across splits and internally), with one
   targeted augmentation round after error analysis (added 60 web_search
   examples pairing technical vocabulary with recency framing).

2. **Model**: Qwen2.5-0.5B-Instruct, fine-tuned as a 4-class
   `AutoModelForSequenceClassification` (NOT generative/chat format -- a
   classification head was deliberately chosen for single-forward-pass speed
   and zero output-parsing risk). LoRA (r=8, alpha=16, dropout=0.1) on
   q_proj/k_proj/v_proj/o_proj, then merged into the base model for standalone
   deployment.

3. **Result**: 95.3% test accuracy, 95.2% macro F1. Per-class: code_tool
   94.1% F1, direct_answer 94.3% F1, rag_tool 97.2% F1, web_search 95.1% F1.

4. **Benchmark vs LLM baseline** (zero-shot Claude as judge, then real Groq
   API for latency): LLM baseline scored 96.9% accuracy (slightly higher than
   the SLM). BUT the SLM is 3.3x faster (110ms vs 365ms mean latency) and
   140x smaller (0.5B vs 70B params). The project's real claim is NOT "SLM
   beats LLM on accuracy" -- it's "near-parity accuracy at a fraction of the
   cost/latency," which is the actually-defensible, more sophisticated
   finding.

5. **Pushed to Hugging Face**: model is live at
   `naveenllama007/qwen2.5-0.5b-intent-router` (public, merged/standalone,
   no PEFT adapter needed -- can be loaded directly via
   `AutoModelForSequenceClassification.from_pretrained(...)`).
   Label mapping (IMPORTANT, get this from the model's config, but as of the
   last training run it was alphabetically sorted):
   `{"code_tool": 0, "direct_answer": 1, "rag_tool": 2, "web_search": 3}`
   (id2label / label2id -- verify against `model.config.id2label` when you
   load it, don't hardcode without checking, since label order depends on
   `sorted(train_df["label"].unique())` at training time).

## What Phase 6 needs to build NOW

A LangGraph agent with this SLM as the entry-point router node, dispatching
to 4 downstream nodes:

```
User query
    -> [router node: calls the HF model, gets one of 4 labels]
    -> dispatches to one of:
        - rag_tool node   (placeholder/stub is fine for now -- a real RAG
                            pipeline is a separate, larger project)
        - code_tool node  (could call an LLM with a "you are a coding
                            assistant" system prompt, or be a stub)
        - web_search node (could use a real search tool, or be a stub)
        - direct_answer node (LLM call with no special tools, answers
                              directly from its own knowledge)
    -> returns final response to user
```

### Implementation notes / constraints

- Load the router model from Hugging Face:
  `AutoModelForSequenceClassification.from_pretrained("naveenllama007/qwen2.5-0.5b-intent-router")`
  and the matching tokenizer from the same repo ID.
- Router inference: tokenize the query, single forward pass, `argmax` over
  logits, map back to the label string via the model's own `id2label` config
  (don't hardcode the mapping -- read it from `model.config.id2label`).
- This is a CPU-friendly model (0.5B, can run without GPU if needed for local
  dev, though it'll be faster with one).
- Framework: LangGraph (the user has prior experience with LangGraph from
  earlier projects -- a recruitment pipeline and a debugging assignment).

### Downstream nodes -- ALL FOUR SHOULD BE REAL (decided, not stubs):

- **code_tool**: real LLM call via Groq (llama-3.3-70b-versatile), system
  prompt framing it as a coding assistant (write/debug/explain/review code).
- **web_search**: real web search via Tavily (decided -- user has a
  `TAVILY_API_KEY` set up in `.env`). Use the `tavily-python` client or
  LangChain's `TavilySearchResults` tool, then feed search results into an
  LLM call (Groq) to synthesize a final answer from the retrieved snippets.
- **direct_answer**: real LLM call via Groq, no special tools, answers
  directly from the model's own knowledge.
- **rag_tool**: real or stub is acceptable per the user, but prefer REAL if
  feasible quickly -- e.g. a small local FAISS or Chroma index over a few
  sample "internal" documents (the user has built RAG pipelines with
  ChromaDB/FAISS + sentence-transformers before, so this is familiar
  territory). If a full real RAG pipeline is too much scope for this phase,
  a clearly-labeled stub is fine, but ask the user first rather than
  assuming.
- Groq API key: the user already has one (used throughout this project).
  Load it from an environment variable (e.g. `GROQ_API_KEY`), do NOT
  hardcode it anywhere or ask the user to paste it into a file.
- API keys live in a `.env` file at project root (not committed to git):
  `GROQ_API_KEY=...` and `TAVILY_API_KEY=...`. Use `python-dotenv` to load
  them. Remind the user to add `.env` to `.gitignore` if they set up git.

### Interface: Streamlit web UI (decided)

- Build a simple local Streamlit app:
  - Text input box for the user's query
  - On submit: show (a) which category the router picked, (b) the routing
    latency (ms) for that single query -- ties back to the project's
    latency benchmark story, (c) the final response from whichever
    downstream node was selected
  - Nice-to-have: a small expandable section showing the raw router logits/
    confidence per category, since that's an easy, visually compelling way
    to demo the model actually working
  - Keep it simple -- this is a demo/case-study artifact, not a production
    app. No need for auth, persistence, or multi-turn chat history unless
    the user asks for it later.

## Project conventions established so far (carry these forward)

- The user (Jb) prefers explanations in bullet points over long paragraphs.
- One concept/step at a time, with concrete code, not abstract theory.
- The user is a GenAI intern building a portfolio/case-study project --
  code should be clean enough to demo and explain confidently, with comments
  explaining *why*, not just *what*.
- Methodological honesty matters a lot in this project (e.g. the model card
  explicitly documents that the LLM baseline scored slightly higher on
  accuracy). Don't oversell results when writing any docs/READMEs for this
  agent phase either.

## Files that exist from earlier phases (for reference, not all may be on
this machine -- they were built/run in Google Colab)

- `generate_data.py` -- synthetic data generation via Groq
- `dedup_check.py` -- cross-split (train/val/test) near-duplicate removal
- `dedup_check_internal.py` -- within-train near-duplicate removal
- `augment_web_search.py` -- targeted augmentation after error analysis
- `finetune_router.py` -- LoRA fine-tuning notebook/script
- `inspect_test_errors.py` -- per-class error analysis / confusion matrix
- `latency_benchmark.py` -- real latency timing, SLM vs Groq LLM
- `MODEL_CARD.md` -- the README.md pushed to the Hugging Face repo

These don't need to be in this VS Code project unless useful for reference --
the HF model is already trained and pushed, so this new project only needs
to *consume* the model, not retrain it.