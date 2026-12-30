# Arabic FAQ RAG

Arabic FAQ retrieval using multilingual E5 embeddings, FAISS vector search, intent classification and intent-aware reranking.

[Live Demo](https://arabic-faq-rag.streamlit.app/) · [Models and Artifacts](https://huggingface.co/AbdelrahmanAkl/Arabic-FAQ-RAG) · [Notebook](notebooks/Arabic_FAQ_RAG.ipynb)

## Overview

Customers ask the same question in many different ways, and keyword search often misses the match. This system retrieves existing FAQ answers by meaning, then promotes results that match the type of question being asked.

| Knowledge base question | User question |
|---|---|
| كيف يمكنني إغلاق حسابي؟ | عايز أقفل حسابي نهائيًا، أعمل إيه؟ |

It is retrieval only: no generative model writes or rewrites the answers.

## How It Works

```text
Arabic question
   ├── Intent classifier (TF-IDF + LinearSVC) ──> predicted question type
   └── E5 encoder ──> FAISS search (Top 10)
                              │
              Intent-aware reranking (Top 5)
                              │
                   Answer and its source
```

1. **Intent classification.** A TF-IDF (character 3-5 grams) and LinearSVC pipeline predicts one of 8 question types.
2. **Embedding.** The question is encoded with `intfloat/multilingual-e5-base` (768 dimensions, normalized, `query:` prefix).
3. **Retrieval.** A FAISS `IndexFlatIP` index returns the 10 nearest FAQ chunks.
4. **Reranking.** Candidates with the predicted question type receive a small bonus:

   ```text
   final_score = e5_score + 0.03 * intent_match    (intent_match is 0 or 1)
   ```

5. **Response.** The app shows the best answer with its company, country and domain, followed by related questions. A developer mode exposes scores and IDs.

### Question Types

- Account or subscription management
- Availability, coverage or delivery time
- Billing dispute or account charge
- Comparison between products or plans
- Policy (refund, cancellation, warranty, exchange)
- Pricing or fees
- Product or plan details
- Troubleshooting

## Evaluation

Measured on a held-out set of 500 queries.

**Intent classifier**

| Metric | Score |
|---|---|
| Accuracy | 89.60% |
| Macro F1 | 89.46% |

**Question-type match of retrieved results**

| Strategy | Top-1 | Top-3 (unique results) |
|---|---|---|
| E5 only | 21.80% | 46.60% |
| E5 + BGE reranker | 21.80% | 47.60% |
| E5 + predicted intent (used in the app) | 78.00% | 79.80% |
| E5 + true intent (upper bound) | 85.20% | 85.20% |

These figures show how often results have the correct **question type**. They do not measure whether the returned answer is correct. The reranking weight was also selected on these same 500 queries, so the reranking results may be optimistic.

## Knowledge Base

| Item | Count |
|---|---|
| Source FAQ records | 27,427 |
| Indexed chunks | 164,456 |
| Unique chunk texts | 41,179 |

Each entry carries the question, answer, company, domain, country and question type.

## Getting Started

### Requirements

- Python 3.12 is recommended. The intent model was trained with `scikit-learn==1.6.1`; pin that version in `requirements.txt`.
- An internet connection on first run, to download the models and artifacts.

### Installation

```bash
git clone https://github.com/AbdelrhmanAkl/Arabic-FAQ-RAG.git
cd Arabic-FAQ-RAG
python -m venv venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Linux / macOS
source venv/bin/activate
```

Install and run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Artifacts

Large files are not stored in Git. The app uses local copies if present, and otherwise downloads them from [Hugging Face](https://huggingface.co/AbdelrahmanAkl/Arabic-FAQ-RAG):

```text
data/train_chunks.faiss
data/train_chunks_metadata_v2.parquet
models/intent_classifier.joblib
```

## Project Structure

```text
Arabic-FAQ-RAG/
├── app.py                      # Streamlit interface
├── requirements.txt
├── src/
│   ├── intent.py               # Intent classifier wrapper
│   ├── retrieval.py            # E5 + FAISS retrieval
│   └── reranking.py            # Intent-aware reranker
└── notebooks/
    └── Arabic_FAQ_RAG.ipynb    # Data preparation, experiments and evaluation
```

## Example Queries

```text
عايز أقفل حسابي نهائيًا، أعمل إيه؟
ليه لقيت رسوم زيادة في الفاتورة بتاعتي؟
الدفع فشل عندي والمبلغ اتخصم، هيرجع إمتى؟
إيه شروط استرجاع فلوسي؟
هل فيه فترة مجانية قبل ما أبدأ الاشتراك؟
```

## Limitations

- Answers can come from different companies, so fees and procedures should be checked against the source shown.
- The app has no confidence threshold and may return a result for a question the knowledge base cannot answer.
- About 75% of indexed chunk slots are duplicate text.
- Official answer-level retrieval metrics (Recall@K, MRR) are not yet reported.

## Roadmap

- Answer-level evaluation with Recall@K and MRR
- Confidence estimation and rejection of unanswerable questions
- Index deduplication
- Hybrid keyword and semantic retrieval
- Better dialect handling
- LLM answer generation grounded in retrieved results

## Author

**Eng. Abdelrahman Ahmed Akl**, AI / ML Engineer
