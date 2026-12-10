import json
import duckdb
import faiss
import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI(title="NYC Taxi Data-to-Insight RAG API", version="1.0.0")

# Load embedding model, FAISS index, and metadata at startup
print("Loading embedding model and FAISS vector store...")
embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
faiss_index = faiss.read_index("vector_store/gold_kpis.index")
with open("vector_store/metadata.json", "r", encoding="utf-8") as f:
    metadata_store = json.load(f)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"
GOLD_PARQUET_PATH = "data/gold_export/gold_kpis.parquet"


class QueryRequest(BaseModel):
    q: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    confidence: float


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "data-to-insight-rag",
        "indexed_records": faiss_index.ntotal,
        "llm_model": OLLAMA_MODEL,
    }


def run_sql_summary(question: str) -> str:
    """Fetch aggregate SQL context from the Gold table via DuckDB."""
    con = duckdb.connect()
    top_zones = con.execute(f"""
        SELECT 
            PULocationID AS zone_id,
            SUM(total_trips) AS total_trips,
            ROUND(AVG(avg_fare), 2) AS avg_fare,
            ROUND(AVG(avg_distance_miles), 2) AS avg_distance,
            ROUND(SUM(total_revenue), 2) AS total_revenue
        FROM '{GOLD_PARQUET_PATH}'
        GROUP BY PULocationID
        ORDER BY total_trips DESC
        LIMIT 5
    """).df()

    overall_stats = con.execute(f"""
        SELECT 
            COUNT(*) AS total_gold_rows,
            SUM(total_trips) AS total_trips_analyzed,
            ROUND(AVG(avg_fare), 2) AS global_avg_fare,
            ROUND(MAX(avg_fare), 2) AS max_zone_avg_fare
        FROM '{GOLD_PARQUET_PATH}'
    """).df()

    return (
        f"Overall Gold Table Summary:\n{overall_stats.to_string(index=False)}\n\n"
        f"Top 5 Busiest Taxi Pickup Zones (SQL Aggregation):\n{top_zones.to_string(index=False)}"
    )


def vector_search(question: str, top_k: int = 4):
    """Retrieve top-k semantic matches from FAISS."""
    q_vec = embed_model.encode([question], normalize_embeddings=True)
    q_vec = np.array(q_vec, dtype="float32")
    scores, indices = faiss_index.search(q_vec, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            item = metadata_store[idx].copy()
            item["similarity_score"] = float(score)
            results.append(item)
    return results


@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest):
    question = payload.q.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question 'q' cannot be empty.")

    # 1. Hybrid Retrieval: Vector Search + DuckDB SQL Context
    retrieved_rows = vector_search(question, top_k=4)
    sql_context = run_sql_summary(question)

    vector_context = "\n".join(
        [f"- [row_id: {r['row_id']}] {r['summary']}" for r in retrieved_rows]
    )

    prompt = f"""You are a precise Data Analytics Assistant answering questions strictly from the provided NYC Taxi Gold KPI data.
Use the SQL aggregations and retrieved records below to answer the user's question accurately and concisely. Include exact numbers and zone IDs where relevant.

--- SQL AGGREGATION CONTEXT (DuckDB) ---
{sql_context}

--- RETRIEVED GOLD RECORDS (Vector Search) ---
{vector_context}

User Question: {question}
Answer:"""

    # 2. Generate Answer using Local Ollama LLM
    try:
        resp = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=60,
        )
        resp.raise_for_status()
        answer_text = resp.json().get("response", "").strip()
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"Ollama LLM call failed. Ensure Ollama is running (`ollama run {OLLAMA_MODEL}`). Error: {str(e)}",
        )

    # 3. Format Citations & Confidence Score
    sources = ["table: gold.taxi_kpis"]
    for r in retrieved_rows[:3]:
        sources.append(f"row_id: {r['row_id']}")

    avg_sim = float(np.mean([r["similarity_score"] for r in retrieved_rows])) if retrieved_rows else 0.75
    confidence = round(min(max(avg_sim, 0.50), 0.99), 2)

    return QueryResponse(
        answer=answer_text,
        sources=sources,
        confidence=confidence,
    )