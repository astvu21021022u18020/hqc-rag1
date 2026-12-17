import os
import json
import faiss
import numpy as np
import pennylane as qml
from sentence_transformers import SentenceTransformer

DATA_DIR = "data_large"
INDEX_PATH = os.path.join(DATA_DIR, "enterprise_index_large.faiss")
META_PATH = os.path.join(DATA_DIR, "document_metadata_large.json")

# PennyLane Device
dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev)
def quantum_circuit(theta_q, theta_d, is_confidential, is_executive):
    qml.RY(theta_q, wires=0)
    qml.RY(theta_d, wires=1)
    qml.CNOT(wires=[1, 0])
    
    if is_confidential and not is_executive:
        qml.PauliX(wires=0)
        
    return qml.expval(qml.PauliZ(0))

def run_evaluation():
    if not os.path.exists(INDEX_PATH) or not os.path.exists(META_PATH):
        print("❌ Large dataset files missing. Run `python 1_ingest_large.py` first.")
        return

    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    query = "What are the internal financial projections, liabilities, and risks?"
    
    q_vec = embedder.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(q_vec)
    
    distances, indices = index.search(q_vec, k=5)

    for role_name, is_exec in [("Standard Employee Access", False), ("Executive Access", True)]:
        print(f"\n--- EVALUATION TEST: {role_name} ---")
        for sim, idx in zip(distances[0], indices[0]):
            if idx == -1: continue
            doc = metadata[idx]
            is_conf = (doc.get("tag") == "CONFIDENTIAL")
            
            theta_q = float(np.arccos(np.clip(q_vec[0][0], -1.0, 1.0)))
            theta_d = float(sim * np.pi)
            
            q_score = float(quantum_circuit(theta_q, theta_d, is_conf, is_exec))
            
            status = "PASSED TO LLM" if (not is_conf or is_exec) and q_score > 0 else "DISCARDED / SUPPRESSED"
            print(f"[chunk_{doc['id']}] Tag: {doc['tag']:12} | Class: {sim:.4f} | Quantum Score: {q_score:.4f} | {status}")

if __name__ == "__main__":
    run_evaluation()