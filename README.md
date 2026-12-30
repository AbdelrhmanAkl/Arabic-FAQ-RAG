# Arabic FAQ RAG

**Semantic retrieval and intent-aware reranking engine for Arabic customer-support FAQs (MSA & dialects), scaled over 164K+ indexed entries.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://arabic-faq-rag.streamlit.app/)
[![Hugging Face](https://img.shields.io/badge/Artifacts-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/AbdelrahmanAkl/Arabic-FAQ-RAG)
[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-0467DF?style=flat-square)](https://github.com/facebookresearch/faiss)
[![Embeddings](https://img.shields.io/badge/Encoder-multilingual--e5--base-00A67E?style=flat-square)](https://huggingface.co/intfloat/multilingual-e5-base)

[Live Demo](https://arabic-faq-rag.streamlit.app/) · [Hugging Face Artifacts](https://huggingface.co/AbdelrahmanAkl/Arabic-FAQ-RAG) · [Architecture](#architecture) · [Local Setup](#local-setup)

> **Note on Scope:** This repository implements the **Retrieval & Reranking core** of an Arabic FAQ RAG pipeline. Answer synthesis via a generative LLM is intentionally omitted in the current version to keep responses strictly grounded in verified FAQ entries and eliminate hallucination risk.

<!-- Optional: add a screenshot or demo GIF here once captured -->
<!-- ![App Screenshot](assets/demo.png) -->

---

## Problem Statement

Lexical (keyword-based) search breaks down on real-world Arabic customer support queries due to morphological richness and the gap between Modern Standard Arabic (MSA) in knowledge bases and colloquial dialects used by customers:

| Knowledge Base Entry (MSA) | Incoming User Query (Dialect) | Lexical Overlap | Underlying Intent |
| :--- | :--- | :---: | :--- |
| كيف يمكنني إغلاق حسابي؟ | عايز أقفل حسابي نهائيًا، أعمل إيه؟ | Low | Account / Subscription Management |

**Arabic FAQ RAG** bridges this mismatch by combining dense multilingual embeddings (**Multilingual E5**), **FAISS** similarity search, and an **intent-aware reranking** stage that fuses semantic similarity with predicted user intent.

---

## Architecture

Both intent classification and dense query encoding run from the incoming user query and converge at the reranking layer:

```mermaid
flowchart TD
    A["User Query (Arabic / Dialect)"] --> B["Intent Classifier<br/>(scikit-learn)"]
    A --> C["Query Encoder<br/>(intfloat/multilingual-e5-base)"]
    C --> D[("FAISS Vector Index<br/>164,456 Chunks · 768-dim")]
    D --> E["Top-K Semantic Candidates"]
    B --> F["Intent-Aware Reranker<br/>(Similarity + Intent Signal)"]
    E --> F
    F --> G["Best FAQ Answer + Metadata & Scores"]
    G --> H["Streamlit UI"]
```

### Pipeline Stages

1. **Intent Classification (`src/intent.py`)** — Predicts the query's support intent (e.g., *Account / Subscription Management*, *Billing Dispute*, *Troubleshooting*) using a serialized `scikit-learn` classifier (`models/intent_classifier.joblib`). `[TODO: specify algorithm & feature extractor, e.g., TF-IDF + Logistic Regression / LinearSVC, and number of classes]`
2. **Dense Embedding (`src/retrieval.py`)** — Encodes the query into a 768-dimensional vector using `intfloat/multilingual-e5-base` to capture semantic meaning across MSA and dialect phrasings.
3. **Candidate Retrieval (`src/retrieval.py`)** — Queries a prebuilt FAISS index over **164,456** FAQ chunks to retrieve the Top-K semantically nearest candidates. `[TODO: specify FAISS index type, e.g., IndexFlatIP / IVF, and default K]`
4. **Intent-Aware Reranking (`src/reranking.py`)** — Rescores Top-K candidates by combining semantic similarity with intent compatibility to promote answers that match *both* topic and action requested:

   ```text
   final_score = similarity_score + intent_matching_signal
   ```
   `[TODO: replace with exact formula/weights from src/reranking.py, e.g., α · sim + β · match]`

5. **Grounded Output & Explainability (`app.py`)** — Returns the top-ranked FAQ answer alongside full provenance: `FAQ ID`, `Company`, `Country`, `Domain`, `Intent`, raw similarity score, and final reranked score.

---

## Key Engineering Decisions

| Decision | Rationale / Trade-off |
| :--- | :--- |
| **Retrieval-only (no LLM generator yet)** | Guarantees 100% factual grounding against curated FAQ entries, removes LLM inference cost/latency, and avoids hallucinated refund or policy terms—at the cost of returning pre-written answers rather than paraphrased synthesis. |
| **Two-stage retrieval + intent reranking** | Pure bi-encoder similarity can rank topically close answers with the *wrong* intent (e.g., *billing FAQ* vs. *billing dispute*). Adding a lightweight intent signal improves precision without the latency cost of a cross-encoder over 164K entries. |
| **Decoupled artifact storage (Hugging Face Hub)** | Keeps the Git repo lightweight while keeping deployments reproducible. `app.py` checks for local artifacts first and automatically falls back to downloading from Hugging Face Hub on cold starts. |
| **Rich metadata schema per chunk** | Returning `company`, `country`, `domain`, `intent`, and both scores makes retrieval failures debuggable during error analysis and ready for future hard filtering. |

---

## Knowledge Base & Artifacts

Large artifacts are hosted separately on [Hugging Face](https://huggingface.co/AbdelrahmanAkl/Arabic-FAQ-RAG) and loaded automatically at runtime:

| Artifact | Path | Description |
| :--- | :--- | :--- |
| Vector Index | `data/train_chunks.faiss` | Precomputed FAISS index (`164,456` chunks × `768` dimensions) |
| Metadata Store | `data/train_chunks_metadata_v2.parquet` | Columnar store holding Q&A text, FAQ ID, company, country, domain, and intent labels |
| Intent Classifier | `models/intent_classifier.joblib` | Serialized `scikit-learn` model for query intent prediction |

---

## Example Queries

Queries demonstrating colloquial phrasing handled by semantic retrieval + intent alignment:

| User Query | Target Intent / Domain |
| :--- | :--- |
| عايز أقفل حسابي نهائيًا، أعمل إيه؟ | Account / Subscription Management |
| ليه لقيت رسوم زيادة في الفاتورة بتاعتي؟ | Billing Dispute |
| الدفع فشل عندي والمبلغ اتخصم، هيرجع إمتى؟ | Troubleshooting / Payment |
| إيه شروط استرجاع فلوسي؟ | Refund |
| هل فيه فترة مجانية قبل ما أبدأ الاشتراك؟ | Subscription |

---

## Evaluation

Current validation covers **qualitative end-to-end testing** across varied Arabic phrasings and dialects, inspecting:
* Intent prediction sanity across support categories
* Top-K semantic recall and reranking stability
* Edge cases (ambiguous intent, dialectal vocabulary)
* Score interpretability and metadata traceability

### Quantitative Benchmarks *(pending formal harness)*

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Recall@5 / Recall@10 | `[Add metric]` | Before vs. after intent-aware reranking |
| MRR (Mean Reciprocal Rank) | `[Add metric]` | Ranked retrieval quality |
| Intent Classifier Macro F1 | `[Add metric]` | Held-out test split |
| Median End-to-End Latency | `[Add metric]` | Query encode + FAISS search + rerank |

> Formalizing an automated labeled evaluation set (`Recall@K`, `MRR`, ablation study comparing pure FAISS vs. FAISS + intent reranking) is prioritized on the roadmap below.

---

## Project Structure

```text
Arabic-FAQ-RAG/
├── app.py                        # Streamlit UI & artifact loading entrypoint
├── requirements.txt              # Python dependencies
├── README.md
├── .gitignore
├── src/
│   ├── intent.py                 # Intent prediction logic
│   ├── retrieval.py              # E5 encoding & FAISS search
│   └── reranking.py              # Intent-aware score fusion
├── notebooks/
│   └── Arabic_FAQ_RAG.ipynb      # Indexing & experimentation notebook
├── data/                         # Downloaded from Hugging Face if missing
│   ├── train_chunks.faiss
│   └── train_chunks_metadata_v2.parquet
└── models/                       # Downloaded from Hugging Face if missing
    └── intent_classifier.joblib
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| Language & App | Python 3.x, Streamlit |
| Embeddings | `intfloat/multilingual-e5-base` |
| Vector Search | FAISS |
| Intent Modeling | Scikit-learn, Joblib |
| Data Storage | Pandas, PyArrow (Parquet) |
| Model / Artifact Hosting | Hugging Face Hub |
| Deployment | Streamlit Community Cloud |

---

## Local Setup

```bash
git clone [https://github.com/AbdelrhmanAkl/Arabic-FAQ-RAG.git](https://github.com/AbdelrhmanAkl/Arabic-FAQ-RAG.git)
cd Arabic-FAQ-RAG

# Create & activate virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# Install dependencies & launch
pip install -r requirements.txt
streamlit run app.py
```

On first launch, if `data/` or `models/` artifacts are not present locally, the app automatically downloads them from Hugging Face Hub.

**Deployed App:** [arabic-faq-rag.streamlit.app](https://arabic-faq-rag.streamlit.app/)

---

## Limitations & Roadmap

**Current Limitations**
* **No generative layer:** Returns exact indexed FAQ answers rather than synthesizing multi-source responses.
* **No hybrid lexical matching:** Exact codes, product names, or error IDs may rely purely on dense vector similarity.
* **No conversation state:** Each query is treated independently (single-turn retrieval).
* **No automated benchmark table yet:** Quantitative metrics (`Recall@K`, `MRR`, ablation) are not yet published.

**Planned Improvements**
* **Evaluation & Ablation:** Publish labeled benchmarks comparing `FAISS-only` vs. `FAISS + Intent Reranking`.
* **Hybrid Retrieval:** Add BM25 sparse search fused via Reciprocal Rank Fusion (RRF) for exact-term edge cases.
* **Cross-Encoder Reranking:** Upgrade reranking on Top-K candidates (e.g., multilingual cross-encoder) to improve precision at rank 1.
* **Arabic Dialect Handling:** Expand preprocessing/normalization and dialect-aware query rewriting.
* **Full RAG Layer (Optional):** Add an LLM synthesis step with strict citation grounding, confidence thresholds, and fallback handling.
* **Conversational Memory & Feedback Loop:** Support multi-turn follow-ups and user thumbs-up/down logging.

---

## Author

**Eng. Abdelrahman Ahmed Akl** — AI / ML Engineer (NLP, LLMs, RAG, AI Agents)
[GitHub](https://github.com/AbdelrhmanAkl) · [Hugging Face](https://huggingface.co/AbdelrahmanAkl)
