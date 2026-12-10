import json
import os
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

def main():
    print("1. Loading Gold KPI table...")
    gold_df = pd.read_parquet("data/gold_export/gold_kpis.parquet")

    # Convert each Gold KPI row into a descriptive text summary
    documents = []
    metadata = []

    for _, row in gold_df.iterrows():
        row_id = int(row["row_id"])
        zone_id = int(row["PULocationID"])
        date_str = str(row["pickup_date"])
        trips = int(row["total_trips"])
        avg_fare = float(row["avg_fare"])
        avg_dist = float(row["avg_distance_miles"])
        avg_tip = float(row["avg_tip"])
        revenue = float(row["total_revenue"])

        summary = (
            f"On {date_str}, NYC Taxi Pickup Zone {zone_id} recorded {trips} total trips "
            f"with an average fare of ${avg_fare:.2f}, average trip distance of {avg_dist:.2f} miles, "
            f"average tip of ${avg_tip:.2f}, and total revenue of ${revenue:.2f}."
        )
        documents.append(summary)
        metadata.append({
            "table": "gold.taxi_kpis",
            "row_id": row_id,
            "zone_id": zone_id,
            "pickup_date": date_str,
            "total_trips": trips,
            "avg_fare": avg_fare,
            "total_revenue": revenue,
            "summary": summary
        })

    print(f"2. Generating embeddings for {len(documents)} Gold KPI rows using BAAI/bge-small-en-v1.5...")
    model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    embeddings = model.encode(documents, normalize_embeddings=True, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype="float32")

    print("3. Building and saving FAISS index + metadata...")
    os.makedirs("vector_store", exist_ok=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Cosine similarity on normalized vectors
    index.add(embeddings)

    faiss.write_index(index, "vector_store/gold_kpis.index")
    with open("vector_store/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done! Indexed {index.ntotal} records into vector_store/gold_kpis.index.")

if __name__ == "__main__":
    main()