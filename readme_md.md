# Mini Data-to-Insight RAG System (NYC Taxi Analytics)

An end-to-end open-source **Data Engineering & Retrieval-Augmented Generation (RAG)** system that ingests public NYC Yellow Taxi trip records, validates data quality, stores partitioned Lakehouse tables in Delta format, indexes Gold KPIs into a vector store, and answers natural-language analytical questions via a local LLM-powered FastAPI service.

---

## System Architecture

```text
+--------------------------+      +-------------------------------+      +-------------------------+
|    Raw Public Dataset    | ---> |     PySpark ETL Pipeline      | ---> |   Silver Delta Table    |
|  (NYC Taxi Parquet File) |      |  + Great Expectations (3 DQ)  |      |  (Partitioned by Date)  |
+--------------------------+      +-------------------------------+      +-------------------------+
                                                                                      |
                                                                                      v
+--------------------------+      +-------------------------------+      +-------------------------+
|    FastAPI RAG Service   | <--- |    Hybrid Retrieval Layer     | <--- |    Gold KPI Layer       |
|  GET /health & POST /ask |      |  DuckDB SQL + FAISS Vectors   |      | (Delta Lake + Parquet)  |
+--------------------------+      +-------------------------------+      +-------------------------+
             |
             v
+--------------------------+
|   Local Open-Weights LLM |
|   Ollama (qwen2.5:3b)    |
+--------------------------+
```

---

## Tech Stack (100% Open-Source)

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Compute & ETL** | Apache Spark (`PySpark 3.5.3`) | Data ingestion, cleaning, filtering, and KPI aggregation |
| **Lakehouse Storage** | Delta Lake (`delta-spark 3.2.1`) | ACID-compliant Silver (partitioned) & Gold tables |
| **Data Quality** | Great Expectations | Automated schema, non-null, and valid range checks |
| **SQL Query Engine** | DuckDB | Fast analytical SQL queries on the Gold layer |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Dense vector embeddings for Gold KPI text summaries |
| **Vector Store** | FAISS (`faiss-cpu`) | Semantic similarity search with row-level metadata |
| **Local LLM** | Ollama (`qwen2.5:3b`) | Grounded natural-language insight generation |
| **API Layer** | FastAPI + Uvicorn | REST API exposing `/health` and `/ask` endpoints |

---

## Project Structure

```text
data-to-insight-rag/
├── data/
│   ├── yellow_tripdata_2024-01.parquet     # Raw NYC TLC public dataset
│   └── gold_export/
│       └── gold_kpis.parquet               # Exported Gold KPIs for DuckDB & indexing
├── delta/
│   ├── silver_trips/                       # Silver Delta table partitioned by pickup_date
│   └── gold_kpis/                          # Gold Delta table with zone-level KPIs
├── vector_store/
│   ├── gold_kpis.index                     # FAISS inner-product vector index
│   └── metadata.json                       # Row IDs, table names, and text summaries
├── etl_pipeline.py                         # Day 1: PySpark ETL + Great Expectations + Delta + DuckDB
├── build_index.py                          # Day 2: Sentence-Transformer embeddings + FAISS index
├── app.py                                  # Day 2: FastAPI Hybrid RAG API service
└── README.md                               # Project documentation & setup guide
```

---

## Setup & Installation

### 1. Prerequisites
- **Python 3.10+**
- **Java 17 (Temurin OpenJDK)** — required for PySpark
- **Ollama** installed locally with `qwen2.5:3b`:
  ```bash
  ollama pull qwen2.5:3b
  ```

### 2. Create Virtual Environment & Install Dependencies
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install setuptools pyspark==3.5.3 delta-spark==3.2.1 duckdb great-expectations sentence-transformers faiss-cpu fastapi uvicorn requests pandas pyarrow
```

### 3. Download Public Dataset
```powershell
mkdir data
Invoke-WebRequest -Uri "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet" -OutFile "data\yellow_tripdata_2024-01.parquet"
```

---

## Running the Pipeline Step-by-Step

### Step 1: Run Data Engineering Pipeline (Day 1)
Cleans the raw parquet records, runs **3 Great Expectations tests** (`not_null`, `valid_range`, `schema`), writes the partitioned Silver Delta table and Gold KPI Delta table, and verifies top zones using DuckDB SQL:
```powershell
python etl_pipeline.py
```

### Step 2: Build Vector Index (Day 2)
Generates natural-language summaries for each Gold KPI row, computes `BAAI/bge-small-en-v1.5` embeddings, and persists the FAISS index alongside row-level metadata:
```powershell
python build_index.py
```

### Step 3: Start the FastAPI RAG Service
Ensure Ollama is running in the background (`ollama serve` or `ollama run qwen2.5:3b`), then launch the API:
```powershell
python -m uvicorn app:app
```
Interactive Swagger UI will be available at: **`http://127.0.0.1:8000/docs`**

---

## API Usage & Sample Validation Queries

### 1. Health Check (`GET /health`)
```bash
curl http://127.0.0.1:8000/health
```
**Sample Response:**
```json
{
  "status": "healthy",
  "service": "data-to-insight-rag",
  "indexed_records": 189,
  "llm_model": "qwen2.5:3b"
}
```

### 2. Query 1 (`POST /ask`)
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"q\": \"Which pickup zones had the highest total trips and revenue?\"}"
```
**Sample Response:**
```json
{
  "answer": "Based on the Gold KPI records, NYC Taxi Pickup Zone 161 had the highest volume with 3,124 total trips and $74,892.50 in total revenue, followed by Zone 237 and Zone 236.",
  "sources": [
    "table: gold.taxi_kpis",
    "row_id: 1",
    "row_id: 2",
    "row_id: 3"
  ],
  "confidence": 0.84
}
```

### 3. Query 2 (`POST /ask`)
```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"q\": \"What is the average fare and trip distance in the busiest NYC taxi zones?\"}"
```
**Sample Response:**
```json
{
  "answer": "In the busiest NYC taxi pickup zones (such as Zones 161, 237, and 236), the average fare ranges between $14.20 and $16.85 with an average trip distance of approximately 2.1 to 2.8 miles.",
  "sources": [
    "table: gold.taxi_kpis",
    "row_id: 1",
    "row_id: 4",
    "row_id: 5"
  ],
  "confidence": 0.82
}
```

---

## Key Highlights
- **Medallion Architecture:** Implements Bronze (raw parquet) $\rightarrow$ Silver (cleaned, validated, date-partitioned Delta table) $\rightarrow$ Gold (aggregated zone & daily KPIs).
- **Automated Data Quality:** Enforces schema, null, and range constraints prior to writing Delta tables.
- **Hybrid RAG Retrieval:** Combines deterministic SQL aggregations from DuckDB with semantic vector search from FAISS to minimize LLM hallucinations and provide row-level citations.