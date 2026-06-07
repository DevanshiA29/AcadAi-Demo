import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


APP_TITLE = "AcadAI"
DEFAULT_TOP_K = 5


@dataclass
class Chunk:
    doc_id: str
    source: str
    page: int
    text: str


DEMO_CHUNKS = [
    Chunk(
        "dbms_notes.pdf::12",
        "dbms_notes.pdf",
        12,
        "Normalization in DBMS is a design technique that organizes relations to reduce redundancy and avoid update, insertion, and deletion anomalies. First normal form removes repeating groups. Second normal form removes partial dependency. Third normal form removes transitive dependency.",
    ),
    Chunk(
        "dbms_notes.pdf::13",
        "dbms_notes.pdf",
        13,
        "A primary key uniquely identifies each row in a relation. A foreign key is an attribute in one relation that references the primary key of another relation and helps maintain referential integrity.",
    ),
    Chunk(
        "os_notes.pdf::8",
        "os_notes.pdf",
        8,
        "Deadlock is a condition where a set of processes are blocked because each process is holding a resource and waiting for another resource held by another process. The necessary conditions are mutual exclusion, hold and wait, no preemption, and circular wait.",
    ),
    Chunk(
        "os_notes.pdf::18",
        "os_notes.pdf",
        18,
        "Paging is a memory management scheme that divides logical memory into fixed-size pages and physical memory into frames. It removes external fragmentation and uses a page table to translate logical addresses into physical addresses.",
    ),
    Chunk(
        "dsa_notes.pdf::21",
        "dsa_notes.pdf",
        21,
        "Recursion is a programming technique where a function calls itself to solve smaller instances of the same problem. A recursive solution needs a base case and a recursive case, such as factorial n = n times factorial n minus 1.",
    ),
]


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def quote(text: str, limit: int = 260) -> str:
    text = clean_text(text)
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def keyword_overlap(query: str, text: str) -> float:
    query_terms = {term for term in tokenize(query) if len(term) > 2}
    if not query_terms:
        return 0.0
    text_terms = set(tokenize(text))
    return len(query_terms & text_terms) / len(query_terms)


def split_text(text: str, source: str, page: int, chunk_size: int = 900, overlap: int = 180) -> List[Chunk]:
    text = clean_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    idx = 1
    while start < len(text):
        part = text[start : start + chunk_size]
        if len(part) > 80:
            chunks.append(Chunk(f"{source}::{page}.{idx}", source, page, part))
        start += max(1, chunk_size - overlap)
        idx += 1
    return chunks


def read_pdf_uploads(files) -> Tuple[List[Chunk], List[str]]:
    chunks: List[Chunk] = []
    skipped: List[str] = []
    if not files:
        return chunks, skipped
    try:
        from pypdf import PdfReader
    except Exception:
        return [], ["PDF upload needs pypdf. Run: pip install pypdf"]

    for file in files:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file.read())
                path = tmp.name
            reader = PdfReader(path)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                chunks.extend(split_text(text, file.name, page_num))
        except Exception as exc:
            skipped.append(f"{file.name}: {type(exc).__name__}: {exc}")
    return chunks, skipped


def build_index(chunks: List[Chunk]):
    corpus = [chunk.text for chunk in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vectorizer.fit_transform(corpus)
    return vectorizer, matrix


def retrieve(query: str, chunks: List[Chunk], top_k: int = DEFAULT_TOP_K):
    if not chunks:
        return [], {"match": False, "reason": "No database chunks available", "overlap": 0.0}
    vectorizer, matrix = build_index(chunks)
    query_vector = vectorizer.transform([query])
    similarities = cosine_similarity(query_vector, matrix).ravel()
    ranked = np.argsort(similarities)[::-1][:top_k]
    results = []
    for rank, idx in enumerate(ranked, start=1):
        chunk = chunks[int(idx)]
        overlap = keyword_overlap(query, chunk.text)
        results.append(
            {
                "rank": rank,
                "doc_id": chunk.doc_id,
                "source": chunk.source,
                "page": chunk.page,
                "score": float(similarities[int(idx)]),
                "overlap": overlap,
                "evidence": quote(chunk.text),
                "text": chunk.text,
            }
        )
    best_score = float(similarities[int(ranked[0])]) if len(ranked) else 0.0
    combined_text = " ".join(row["text"] for row in results[:3])
    overlap = keyword_overlap(query, combined_text)
    match = best_score >= 0.18 or overlap >= 0.34
    reason = f"best retrieval score {best_score:.2f}, keyword overlap {overlap:.0%}"
    return results, {"match": match, "reason": reason, "overlap": overlap, "best_score": best_score}


def web_search(query: str, top_k: int = 5):
    rows = []
    try:
        response = requests.post(
            "https://duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for result in soup.select(".result"):
            title_el = result.select_one(".result__a")
            snippet_el = result.select_one(".result__snippet")
            if not title_el:
                continue
            rows.append(
                {
                    "doc_id": f"web::{len(rows) + 1}",
                    "title": clean_text(title_el.get_text(" ")),
                    "url": title_el.get("href") or "",
                    "snippet": clean_text(snippet_el.get_text(" ") if snippet_el else ""),
                }
            )
            if len(rows) >= top_k:
                break
    except Exception as exc:
        rows.append({"doc_id": "web::provider-note", "title": "DuckDuckGo unavailable", "url": "", "snippet": str(exc)})

    if len([row for row in rows if row["doc_id"].startswith("web::") and row["doc_id"] != "web::provider-note"]) >= top_k:
        return rows[:top_k]

    try:
        wiki = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": query, "format": "json", "utf8": 1},
            headers={"User-Agent": "AcadAI-local-demo/1.0"},
            timeout=10,
        )
        wiki.raise_for_status()
        for item in wiki.json().get("query", {}).get("search", []):
            title = clean_text(item.get("title", ""))
            snippet = clean_text(BeautifulSoup(item.get("snippet", ""), "html.parser").get_text(" "))
            if not title:
                continue
            rows.append(
                {
                    "doc_id": f"web::{len(rows) + 1}",
                    "title": title,
                    "url": "https://en.wikipedia.org/wiki/" + title.replace(" ", "_"),
                    "snippet": snippet,
                }
            )
            if len(rows) >= top_k:
                break
    except Exception as exc:
        rows.append({"doc_id": "web::error", "title": "Web search unavailable", "url": "", "snippet": str(exc)})

    useful = [row for row in rows if row["doc_id"] not in {"web::provider-note", "web::error"}]
    return useful[:top_k] if useful else rows[:top_k]


def call_mistral(query: str, evidence: str, source: str, difficulty: str) -> str:
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        return ""
    prompt = (
        "You are AcadAI, a source-grounded academic tutor. "
        "Use only the evidence below. If evidence is insufficient, say NOT_FOUND. "
        "Explain clearly for the requested difficulty and cite evidence ids.\n\n"
        f"Difficulty: {difficulty}\nSource type: {source}\nQuestion: {query}\nEvidence:\n{evidence}"
    )
    try:
        response = requests.post(
            "https://api.mistral.ai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": os.getenv("ACADAI_LLM_MODEL", "mistral-large-latest"),
                "temperature": 0.1,
                "messages": [{"role": "user", "content": prompt}],
            },
            timeout=25,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as exc:
        return f"LLM call failed, using grounded fallback. Reason: {type(exc).__name__}: {exc}\n\n"


def generate_answer(query: str, difficulty: str, db_rows, web_rows, source: str) -> str:
    if source == "PDF database":
        evidence = "\n\n".join(f"[{r['doc_id']}] {r['evidence']}" for r in db_rows)
    else:
        evidence = "\n\n".join(f"[{r['doc_id']}] {r['title']}. {r['snippet']} URL: {r['url']}" for r in web_rows)

    llm_text = call_mistral(query, evidence, source, difficulty)
    if llm_text and not llm_text.startswith("LLM call failed"):
        return llm_text

    if source == "PDF database":
        lines = [
            f"**Answer ({difficulty})**",
            "I found matching evidence in your academic database. Here is the grounded explanation:",
        ]
        for row in db_rows[:3]:
            lines.append(f"- **{row['doc_id']}**: {row['evidence']}")
        lines.append("\n**Cited Evidence**")
        lines.extend([f"- `{row['doc_id']}`" for row in db_rows])
        return "\n".join(lines)

    if not web_rows:
        return "NOT_FOUND: I could not find reliable evidence in the PDF database or web fallback."
    lines = [
        f"**Answer ({difficulty})**",
        "I did not find a strong match in the local academic database, so I used web search fallback. Verify these links before submitting academic work.",
    ]
    for row in web_rows[:3]:
        lines.append(f"- **[{row['doc_id']}] {row['title']}**: {row['snippet']}  \n  {row['url']}")
    if llm_text:
        lines.append("\n" + llm_text)
    return "\n".join(lines)


def make_quiz(topic: str, source_rows) -> List[Dict[str, str]]:
    base = source_rows[0]["evidence"] if source_rows and "evidence" in source_rows[0] else topic
    return [
        {
            "Question": f"What is the best source to review first for '{topic}'?",
            "A": "The highest-ranked cited evidence",
            "B": "An unrelated source",
            "C": "A random page",
            "D": "No source",
            "Answer": "A",
            "Explanation": f"The top result is grounded in: {quote(base, 120)}",
            "Difficulty": "Beginner",
        },
        {
            "Question": "Why does AcadAI show citations?",
            "A": "To decorate the answer",
            "B": "To make evidence traceable",
            "C": "To hide uncertainty",
            "D": "To skip retrieval",
            "Answer": "B",
            "Explanation": "Citations let a student verify the exact page or web source.",
            "Difficulty": "Intermediate",
        },
    ]


def compute_metrics(source: str, rows_count: int, citations: int, latency: float, db_match: bool):
    confidence = 0.0 if rows_count == 0 else min(1.0, 0.35 + rows_count * 0.08 + citations * 0.12 + (0.21 if db_match else 0.0))
    return {
        "Answer source": source,
        "Confidence": f"{round(confidence * 100)}%",
        "Evidence found": rows_count,
        "Citations shown": citations,
        "Web fallback used": "Yes" if source == "Web search fallback" else "No",
        "Needs review": "Yes" if source != "PDF database" or confidence < 0.7 else "No",
        "Response time": f"{latency:.2f} sec",
    }


def save_history(event: Dict):
    history = st.session_state.setdefault("history", [])
    history.append({"time": datetime.now().strftime("%H:%M:%S"), **event})


def metric_card(label: str, value: str, tone: str = "neutral"):
    st.markdown(
        f"""
        <div class="metric-card metric-{tone}">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_chip(label: str, value: str, tone: str = "neutral"):
    st.markdown(
        f"<span class='status-chip chip-{tone}'><span>{label}</span><strong>{value}</strong></span>",
        unsafe_allow_html=True,
    )


def section_header(title: str, caption: str = ""):
    st.markdown(
        f"""
        <div class="section-heading">
          <h3>{title}</h3>
          <p>{caption}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="AcadAI", page_icon="A", layout="wide")

st.markdown(
    """
    <style>
    :root {
      --ink:#172033; --muted:#647084; --soft:#f6f8fb; --line:#dde5ee;
      --brand:#0f766e; --brand-2:#2563eb; --amber:#b45309; --rose:#be123c;
      --ok-bg:#e8f7f3; --ok-line:#9bd9ca; --warn-bg:#fff7ed; --warn-line:#fed7aa;
      --info-bg:#eef6ff; --info-line:#bfdbfe;
    }
    .main .block-container { padding-top: 1.1rem; max-width: 1260px; }
    h1, h2, h3 { color: var(--ink); letter-spacing: 0; }
    div[data-testid="stSidebar"] { background:#fbfcfe; border-right:1px solid var(--line); }
    div[data-testid="stSidebar"] h2, div[data-testid="stSidebar"] h3 { color:var(--ink); }
    .hero {
      border:1px solid var(--line); border-radius:8px; padding:22px 24px;
      background:
        radial-gradient(circle at 12% 20%, rgba(15,118,110,.14), transparent 34%),
        radial-gradient(circle at 92% 8%, rgba(37,99,235,.12), transparent 32%),
        linear-gradient(135deg,#ffffff,#f4f8fb);
      box-shadow:0 16px 34px rgba(15,23,42,.06);
      margin-bottom:14px;
    }
    .hero-grid { display:grid; grid-template-columns: 1.4fr .9fr; gap:20px; align-items:end; }
    .eyebrow { color:var(--brand); font-weight:800; font-size:12px; text-transform:uppercase; letter-spacing:.08em; margin-bottom:6px; }
    .hero h1 { font-size:34px; line-height:1.08; margin:0 0 8px 0; }
    .hero p { color:var(--muted); font-size:15px; margin:0; max-width:760px; }
    .pipeline {
      border:1px solid var(--line); border-radius:8px; background:rgba(255,255,255,.78);
      padding:14px; display:grid; gap:9px;
    }
    .pipeline-step { display:flex; justify-content:space-between; gap:10px; color:var(--ink); font-weight:700; font-size:13px; }
    .pipeline-step span { color:var(--muted); font-weight:600; }
    .status-chip {
      display:inline-flex; align-items:center; justify-content:space-between; gap:10px;
      padding:8px 10px; border-radius:999px; border:1px solid var(--line);
      background:#fff; color:var(--muted); font-size:12px; margin:0 7px 7px 0;
    }
    .status-chip strong { color:var(--ink); font-size:12px; }
    .chip-ok { background:var(--ok-bg); border-color:var(--ok-line); }
    .chip-warn { background:var(--warn-bg); border-color:var(--warn-line); }
    .chip-info { background:var(--info-bg); border-color:var(--info-line); }
    .metric-card {
      border:1px solid var(--line); border-radius:8px; padding:14px 14px 13px 14px;
      background:white; min-height:92px; box-shadow:0 10px 24px rgba(15,23,42,.045);
    }
    .metric-ok { border-color:var(--ok-line); background:linear-gradient(180deg,#ffffff,var(--ok-bg)); }
    .metric-warn { border-color:var(--warn-line); background:linear-gradient(180deg,#ffffff,var(--warn-bg)); }
    .metric-info { border-color:var(--info-line); background:linear-gradient(180deg,#ffffff,var(--info-bg)); }
    .metric-label { color:var(--muted); font-size:11px; text-transform:uppercase; font-weight:800; letter-spacing:.06em; }
    .metric-value { color:var(--ink); font-size:22px; font-weight:800; margin-top:7px; line-height:1.15; overflow-wrap:anywhere; }
    .answer-card {
      border:1px solid var(--line); border-radius:8px; background:white; padding:18px 20px;
      box-shadow:0 10px 24px rgba(15,23,42,.04);
    }
    .section-heading { margin:14px 0 8px 0; }
    .section-heading h3 { font-size:19px; margin:0 0 3px 0; }
    .section-heading p { color:var(--muted); font-size:13px; margin:0; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] {
      border:1px solid var(--line); border-bottom:none; border-radius:8px 8px 0 0;
      background:#fff; padding:10px 16px;
    }
    .stTabs [aria-selected="true"] { background:#f8fbff; color:var(--brand); }
    .stButton > button {
      border-radius:8px; font-weight:800; border:1px solid var(--brand);
      box-shadow:0 8px 18px rgba(15,118,110,.16);
    }
    div[data-testid="stTextInput"] input { border-radius:8px; border-color:var(--line); }
    @media (max-width: 820px) {
      .hero-grid { grid-template-columns:1fr; }
      .hero h1 { font-size:28px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-grid">
        <div>
          <div class="eyebrow">Agentic academic RAG workspace</div>
          <h1>AcadAI Academic Assistant</h1>
          <p>Ask a study question. AcadAI checks your academic PDFs first, falls back to web search only when evidence is weak, then returns citations, readable data metrics, and a quiz.</p>
        </div>
        <div class="pipeline">
          <div class="pipeline-step">Plan <span>topic + level</span></div>
          <div class="pipeline-step">Retrieve <span>PDF + web fallback</span></div>
          <div class="pipeline-step">Validate <span>citations + review flag</span></div>
          <div class="pipeline-step">Learn <span>quiz + memory</span></div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Workspace")
    st.caption("Bring your own notes or use the built-in demo corpus for a quick walkthrough.")
    uploads = st.file_uploader("Upload academic PDFs", type=["pdf"], accept_multiple_files=True)
    difficulty = st.segmented_control("Tutor level", ["beginner", "intermediate", "advanced"], default="beginner")
    use_web = st.toggle("Allow web fallback", value=True)
    st.divider()
    st.caption("Fallback answers are grounded in retrieved evidence. Add `MISTRAL_API_KEY` for richer generated explanations.")

uploaded_chunks, skipped = read_pdf_uploads(uploads)
chunks = uploaded_chunks if uploaded_chunks else DEMO_CHUNKS
corpus_label = "Uploaded PDFs" if uploaded_chunks else "Demo academic corpus"

top_cols = st.columns(4)
with top_cols[0]:
    status_chip("Corpus", corpus_label, "ok" if uploaded_chunks else "info")
with top_cols[1]:
    status_chip("Chunks", str(len(chunks)), "info")
with top_cols[2]:
    status_chip("LLM", "Mistral" if os.getenv("MISTRAL_API_KEY") else "Fallback", "ok" if os.getenv("MISTRAL_API_KEY") else "warn")
with top_cols[3]:
    status_chip("Web fallback", "On" if use_web else "Off", "ok" if use_web else "warn")

if skipped:
    st.warning("Some PDFs were skipped: " + "; ".join(skipped))

tab_ask, tab_eval, tab_memory = st.tabs(["Ask", "Evaluation", "Memory"])

with tab_ask:
    ask_left, ask_right = st.columns([0.72, 0.28], vertical_alignment="bottom")
    with ask_left:
        query = st.text_input("Ask AcadAI", value="Explain DBMS normalization with an example")
    with ask_right:
        run = st.button("Generate Answer", type="primary", use_container_width=True)
    if run and query.strip():
        started = time.time()
        db_rows, match = retrieve(query, chunks)
        source = "PDF database"
        web_rows = []
        if not match["match"]:
            source = "Web search fallback" if use_web else "No reliable source found"
            web_rows = web_search(query) if use_web else []
        answer = generate_answer(query, difficulty, db_rows, web_rows, source)
        latency = time.time() - started
        evidence_count = len(db_rows) if source == "PDF database" else len(web_rows)
        citation_count = evidence_count if evidence_count else 0
        metrics = compute_metrics(source, evidence_count, citation_count, latency, match["match"])
        save_history({"query": query, "source": source, "confidence": metrics["Confidence"]})

        answer_col, insight_col = st.columns([0.63, 0.37], gap="large")
        with answer_col:
            section_header("Answer", "Grounded response for the selected tutor level.")
            with st.container(border=True):
                st.markdown(answer)

        with insight_col:
            section_header("Data Metrics", "Plain-language quality signals.")
            metric_cols = st.columns(2)
            for idx, (label, value) in enumerate(metrics.items()):
                tone = "ok"
                if label in {"Web fallback used", "Needs review"} and value == "Yes":
                    tone = "warn"
                elif label in {"Answer source", "Response time"}:
                    tone = "info"
                with metric_cols[idx % 2]:
                    metric_card(label, str(value), tone)

        section_header("Evidence Path", "How AcadAI decided whether to trust the PDF database or use web fallback.")
        st.info(f"Database check: {match['reason']}. Selected path: {source}.")
        if source == "PDF database":
            st.dataframe(pd.DataFrame(db_rows).drop(columns=["text"]), width="stretch")
        elif web_rows:
            st.dataframe(pd.DataFrame(web_rows), width="stretch")
        else:
            st.error("No reliable source was found. Try uploading relevant PDFs or enabling web fallback.")

        section_header("Quiz", "Short practice checks generated from the retrieved evidence.")
        quiz_rows = make_quiz(query, db_rows if source == "PDF database" else [])
        st.dataframe(pd.DataFrame(quiz_rows), width="stretch")

with tab_eval:
    section_header("Retrieval Evaluation", "Starter inspection set for checking whether retrieval is useful before building a labeled benchmark.")
    eval_queries = [
        "Explain normalization in DBMS",
        "What is deadlock in operating systems?",
        "Explain recursion with an example",
        "What is paging in memory management?",
        "Explain primary key and foreign key",
    ]
    rows = []
    for q in eval_queries:
        found, match = retrieve(q, chunks)
        rows.append(
            {
                "Query": q,
                "Top source": found[0]["doc_id"] if found else "none",
                "Database match": "Yes" if match["match"] else "No",
                "Why": match["reason"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch")
    st.bar_chart(pd.DataFrame(rows).assign(Match=lambda df: (df["Database match"] == "Yes").astype(int)), x="Query", y="Match")

with tab_memory:
    section_header("Student Memory", "Session history for weak-topic tracking and follow-up practice.")
    history = st.session_state.get("history", [])
    if history:
        st.dataframe(pd.DataFrame(history), width="stretch")
    else:
        st.info("Ask a question to start building session memory.")
