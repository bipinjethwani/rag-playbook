# RAG Playbook

A hands-on workspace for learning Retrieval-Augmented Generation (RAG) concepts using [Haystack](https://haystack.deepset.ai/) and more.

---
---
```mermaid
quadrantChart
    title Semantic Embedding Space (Conceptual)

    x-axis Low Work Context ----> High Work Context
    y-axis Low Animal Context ----> High Animal Context

    "Dogs allowed in office": [0.6, 0.8]
    "Pets on Furry Fridays": [0.7, 0.9]
    "Remote work policy": [0.9, 0.1]
```
---

## Quick Setup

```bash
uv add haystack-ai
uv add chroma-haystack
uv add sentence-transformers
uv run main.py
```

Note: `chromadb` usually gets installed automatically as a dependency of `chroma-haystack`. Add `chromadb` directly only if you want to pin/control its version explicitly.

---


## 🧠 1. Model Landscape (Final — 2026 View)

| Type | What it Does | What’s REALLY happening | Think of it as | Examples |
|---|---|---|---|---|
| 🔍 Embedding Models | Text → Vector | Maps text into **semantic space** / **meaning space**  for similarity search | "Search brain" | MiniLM, MPNet, `text-embedding-3-*` |
| ✍️ LLMs (Text Generation) | Text → Text | Pattern-based token prediction (limited reasoning depth) | "Autocomplete++" | GPT-3.5 |
| 🧠 LLMs (Reasoning Models) | Multi-step thinking | Structured reasoning, decomposition, logical inference | "Thinking brain" | GPT-4, Claude |
| 🤖 Next-Gen Models (Agentic Systems) | Reason + Act + Execute | Combines reasoning + **tool use + planning + self-correction + computer interaction** | "Digital worker" | GPT-5.4, Agents, LangGraph |

---

### 🧩 How They Work Together (RAG + Agents)

```text
User Query
   ↓
Embedding Model → (semantic vector)
   ↓
Vector DB → similarity search (nearest neighbors)
   ↓
Top-K relevant context
   ↓
LLM → reasoning + answer generation
   ↓
Agent Layer (optional) → tool calls, validation, workflows
```

---

## Core Concepts at a Glance

### What is RAG?

**Retrieval-Augmented Generation** = Retrieve relevant documents first, then feed them to an LLM to generate an answer.

```
User Query
   │
   ├──► [1. RETRIEVAL]  Find relevant docs  (embedding model or BM25)
   │         │
   │         ▼
   │    Top-K Documents
   │         │
   └──► [2. GENERATION]  LLM reads docs + query → produces answer
              │
              ▼
         Final Answer
```

---

### Retrieval: BM25 vs Dense (Embedding) vs Hybrid

| | BM25 (Keyword) | Dense (Embedding) | Hybrid |
|---|---|---|---|
| **How it works** | Exact word matching | Converts text → vectors, compares by similarity | Combines both |
| **Good at** | Exact terms, names, IDs | Semantic meaning, paraphrases | Best of both worlds |
| **Misses** | Synonyms, paraphrases | Exact keywords, rare terms | — |
| **Speed** | Very fast | Needs model inference | Slower |
| **Needs a model?** | No | Yes (e.g. `all-mpnet-base-v2`) | Yes |

---

### BM25 Scoring — In Plain English

For each query word, BM25 asks three things and multiplies them together:

| Factor | Question | Effect |
|---|---|---|
| **IDF (rarity)** | How rare is this word across all documents? | Common words ("the") score low; rare words ("kubernetes") score high |
| **TF (frequency)** | How many times does it appear in THIS document? | More = better, but with **diminishing returns** (1st mention matters most) |
| **Length norm** | Is this document unusually long? | Long docs get a slight penalty so they don't dominate |

```
total_score = 0
for each word in query:
    word_score = rarity × frequency_with_saturation × length_adjustment
    total_score += word_score
```

---

### MNIST — A Classic Example of Embeddings in Action

![MNIST Embedding Visualization](assets/mnist.png)

---

### Embedding Model vs LLM

| | Embedding Model | LLM |
|---|---|---|
| **Example** | `all-mpnet-base-v2` | GPT-4, Llama, Claude |
| **Purpose** | Convert text → fixed-size vector of numbers | Generate text |
| **Output** | `[0.12, -0.34, ..., 0.05]` (768 floats) | Words / sentences / paragraphs |
| **Size** | ~110M params | Billions (7B – 400B+) |
| **Can it "talk"?** | No — only produces numbers | Yes |
| **Role in RAG** | **Librarian** — finds the right documents | **Expert** — reads docs and answers the question |

---

### At-a-Glance Model Comparison

| Model Type | Parameters | Size | Use Case | Offline / Online |
|---|---:|---:|---|---|
| `all-MiniLM-L6-v2` | 22M | ~90 MB | Embeddings / retrieval | Offline |
| `all-mpnet-base-v2` | ~110M | ~420 MB | Embeddings / retrieval | Offline |
| `text-embedding-3-small` | Hosted by OpenAI | 1536-d vectors by default | Embeddings / retrieval | Online |
| `text-embedding-3-large` | Hosted by OpenAI | 3072-d vectors by default | Embeddings / retrieval | Online |
| GPT-3.5 | ~175B | ~350 GB | Text generation | Online |
| GPT-4 | not officially published | not officially published | Reasoning / generation | Online |

### Quick Read

| Topic | Interview Answer |
|---|---|
| Which models are for embeddings? | `all-MiniLM-L6-v2`, `all-mpnet-base-v2`, `text-embedding-3-small`, `text-embedding-3-large` |
| Which models are for reasoning / generation? | GPT-family, Claude, Llama-Instruct |
| Can OpenAI `text-embedding-3-*` be downloaded? | No. They are hosted API models, not local downloads. |
| Can OpenAI embeddings be stored in a vector DB? | Yes. They are normal embeddings for Pinecone, Weaviate, Qdrant, pgvector, FAISS, etc. |
| What is adaptive vector sizing? | OpenAI `text-embedding-3` models support a `dimensions` parameter, so you can request shorter embeddings. |
| What must stay consistent? | Same embedding model + same dimension setting for both document and query vectors. |
| Best choice for proprietary workplace docs? | Usually an offline/local embedding model plus a self-hosted vector store, unless policy allows a hosted API. |
| If I change embedding model, do I rebuild the DB? | Usually yes: re-embed corpus + reindex. |

### Reindex Rule

Yes, changing the embedding model usually means rebuilding the vector index.

- You generally must **re-embed all stored documents**, because the old vectors and new query vectors live in different vector spaces.
- If the new model also changes embedding dimension, many vector stores require a **new collection or index** anyway.
- Safe rule: **new embedding model => re-embed corpus + reindex**.
- Common migration pattern: build a **second index in parallel**, test retrieval quality, then cut over.

---

### `all-mpnet-base-v2` — The Default Embedding Model

Haystack's `SentenceTransformersDocumentEmbedder()` defaults to this model.

- **"all"** — trained on a diverse mix of datasets (1B+ text pairs)
- **"mpnet"** — Microsoft's MPNet transformer architecture
- **"base"** — medium size (~110M parameters)
- **"v2"** — second, improved iteration
- **Output** — 768-dimensional vector per sentence

In this project, `SentenceTransformersDocumentEmbedder()` and `SentenceTransformersTextEmbedder()` are local/offline-friendly because they use sentence-transformers models from Hugging Face rather than a hosted API.

---

## What `main.py` Does

```
[Step 1]  3 documents → embedding model → 3 vectors → stored in memory
[Step 2]  "What is Haystack?" → embedding model → 1 query vector
[Step 3]  Cosine similarity: query vector vs each doc vector → ranked results
```

**Sample output:**
```
[0.270] Haystack is an open-source framework for building RAG pipelines.
[0.063] Python was created by Guido van Rossum in 1991.
[0.001] The Eiffel Tower is 330 metres tall and located in Paris.
```

---

## Project Structure

```
rag_playbook/
├── main.py          # Dense retrieval demo (sentence-transformers + Haystack)
├── pyproject.toml   # uv project config
├── README.md        # ← you are here
└── .venv/           # virtual environment (managed by uv)
```

## Dependencies

- `haystack-ai` — RAG pipeline framework
- `sentence-transformers` — embedding models from Hugging Face

---

## Verify It Yourself

- [OpenAI embeddings guide](https://platform.openai.com/docs/guides/embeddings)
- [OpenAI embeddings API reference (`dimensions` parameter)](https://platform.openai.com/docs/api-reference/embeddings/create)
- [OpenAI `text-embedding-3-small`](https://developers.openai.com/api/docs/models/text-embedding-3-small)
- [OpenAI `text-embedding-3-large`](https://developers.openai.com/api/docs/models/text-embedding-3-large)
- [MTEB benchmark overview](https://huggingface.co/blog/mteb)
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard)
