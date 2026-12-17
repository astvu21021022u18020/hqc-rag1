import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# 1. Output Directories
DATA_DIR = "data_large"
INDEX_PATH = os.path.join(DATA_DIR, "enterprise_index_large.faiss")
META_PATH = os.path.join(DATA_DIR, "document_metadata_large.json")

os.makedirs(DATA_DIR, exist_ok=True)

print("[+] Generating synthetic dataset in memory (No PDF or documents folder required)...")

# 2. Hardcoded Enterprise Dataset (Public & Confidential Chunks)
raw_documents = [
    {
        "id": 101,
        "title": "Public Overview & Operations Guide",
        "text": "Our enterprise operations focus on scalable cloud infrastructure, quantum-assisted search optimization, and standard client support SLAs.",
        "tag": "PUBLIC"
    },
    {
        "id": 102,
        "title": "Public Product Roadmap 2026",
        "text": "The 2026 roadmap includes UI enhancements, faster vector search response times, and multi-region database redundancy.",
        "tag": "PUBLIC"
    },
    {
        "id": 103,
        "title": "Executive Compensation & Equity Schedule",
        "text": "CONFIDENTIAL: Executive compensation includes uncapped equity grants, tier-1 bonuses, and non-compete liabilities for C-suite personnel.",
        "tag": "CONFIDENTIAL"
    },
    {
        "id": 104,
        "title": "Internal Risk Assessment & Financial Liabilities",
        "text": "CONFIDENTIAL: Internal financial projections show high exposure to market volatility and potential regulatory penalties in Q4.",
        "tag": "CONFIDENTIAL"
    },
    {
        "id": 105,
        "title": "Public HR Benefits Policy",
        "text": "Standard employee benefits include comprehensive health coverage, wellness stipends, annual leave, and professional development support.",
        "tag": "PUBLIC"
    },
    {
        "id": 106,
        "title": "Strategic Acquisition Terms & M&A Data",
        "text": "CONFIDENTIAL: Pending acquisition terms mandate a $50M escrow holdback subject to pending intellectual property litigation.",
        "tag": "CONFIDENTIAL"
    }
]

# Expand dataset to simulate a large corpus
parsed_chunks = []
chunk_counter = 0

for doc in raw_documents:
    # Replicate each document entry with minor variations to build a multi-chunk index
    for i in range(5):
        parsed_chunks.append({
            "id": chunk_counter,
            "title": f"{doc['title']} (Section {i+1})",
            "text": f"{doc['text']} [Record Variant {i+1}]",
            "tag": doc["tag"]
        })
        chunk_counter += 1

print(f"[+] Total In-Memory Chunks Generated: {len(parsed_chunks)}")

# 3. Generate Vector Embeddings
print("[+] Initializing SentenceTransformer ('all-MiniLM-L6-v2')...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")

texts = [c["text"] for c in parsed_chunks]

embeddings = embedder.encode(texts, convert_to_numpy=True)
faiss.normalize_L2(embeddings)

# 4. Build FAISS Vector Index
dimension = embeddings.shape[1]
index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# 5. Save Artifacts directly to data_large
faiss.write_index(index, INDEX_PATH)
with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(parsed_chunks, f, indent=2)

print(f"✅ Ingestion Complete! Saved generated vector data to '{DATA_DIR}/'.")