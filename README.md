# AcadAI Academic Assistant

AcadAI is an end-to-end academic assistant for semester notes and study material. It retrieves evidence from uploaded PDFs first, falls back to web search only when the local database is weak, and returns cited answers, readable quality metrics, quiz questions, and session memory.

## Features

- PDF upload and text chunking
- Local academic retrieval using TF-IDF similarity
- Web search fallback when local evidence is weak
- Optional Mistral LLM generation through `MISTRAL_API_KEY`
- Source-cited answers with evidence rows
- End-user metrics: answer source, confidence, evidence found, citations shown, review flag, response time
- Quiz generation from retrieved evidence
- Session memory tab
- Evaluation tab for retrieval inspection
- Companion notebook with the fuller RAG/LangGraph/FAISS workflow

## Project Structure

```text
AcadAI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── AcadAI_RAG_Integrated_Updated_with_Eval.ipynb
└── assets/
```

## Requirements

- Python 3.10 or newer
- Internet access for web fallback and optional package installation
- Optional: Mistral API key for generated LLM answers

## Local Setup

```bash
git clone <your-github-repo-url>
cd AcadAI

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Locally

```bash
streamlit run app.py
```

Then open:

```text
http://localhost:8501
```

## Optional LLM Setup

AcadAI works without an LLM key by using grounded extractive fallback answers. For richer generated tutoring answers, set:

```bash
export MISTRAL_API_KEY="your_mistral_api_key"
export ACADAI_LLM_MODEL="mistral-large-latest"
streamlit run app.py
```

## How To Use

1. Start the app with `streamlit run app.py`.
2. Upload one or more academic PDFs from the sidebar.
3. Select tutor level: beginner, intermediate, or advanced.
4. Ask a study question.
5. Review the answer, citations, evidence path, metrics, and quiz.
6. If no strong PDF match exists, AcadAI uses web fallback and marks the answer as needing review.

## Evaluation Workflow

The `Evaluation` tab contains starter queries for retrieval inspection. For real reportable metrics:

1. Create 30-50 academic questions.
2. Label the correct `pdf::page` references for each question.
3. Use the companion notebook to run Precision@k, Recall@k, F1@k, Hit@k, MRR, and nDCG.

Target final-year project metrics:

| Metric | Target |
| --- | ---: |
| Hit@5 | >= 0.85 |
| MRR@5 | >= 0.65 |
| nDCG@5 | >= 0.75 |
| Citation correctness | >= 90% |
| Hallucination rate | < 10% |
| Average response latency | < 8 sec |

## Notebook

`AcadAI_RAG_Integrated_Updated_with_Eval.ipynb` contains the more advanced notebook workflow with LangGraph, FAISS, hybrid retrieval, reranking, hallucination guard, quiz generation, observability, and retrieval evaluation helpers.

## Notes

- Do not commit API keys or `.env` files.
- Web fallback is for discovery and should be verified before academic submission.
- Real retrieval accuracy requires labeled evaluation data.
