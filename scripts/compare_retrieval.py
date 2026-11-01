import json
import logging
from pathlib import Path

from app.embeddings.embedder import Embedder
from app.vectorstore.chroma_store import ChromaVectorStore
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker

logging.basicConfig(level=logging.ERROR)

EVALUATION_FILE = Path("tests/evaluation_questions.json")

def load_questions():
    with open(EVALUATION_FILE, "r", encoding="utf-8") as file:
        return json.load(file)

def run_comparison():
    questions = load_questions()
    embedder = Embedder()
    vector_store = ChromaVectorStore()
    hybrid = HybridRetriever(vector_store=vector_store, embedder=embedder)
    reranker = CrossEncoderReranker()
    
    threshold = 0.95
    
    metrics = {
        "baseline": {"TP": 0, "TN": 0, "FP": 0, "FN": 0},
        "hybrid": {"TP": 0, "TN": 0, "FP": 0, "FN": 0},
        "hybrid_reranked": {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    }
    
    changed_questions = []

    for idx, item in enumerate(questions, 1):
        q = item["question"]
        expected = item["should_find"]
        
        # --- BASELINE ---
        emb = embedder.embed_text(q)
        b_res = vector_store.search(query_embedding=emb, top_k=3)
        b_docs = b_res.get("documents", [[]])[0]
        b_metas = b_res.get("metadatas", [[]])[0]
        b_dists = b_res.get("distances", [[]])[0]
        
        b_predicted = False
        b_best_dist = None
        b_top_source = None
        b_top_page = None
        if b_docs:
            b_best_dist = b_dists[0]
            b_predicted = b_best_dist <= threshold
            b_top_source = b_metas[0].get("source")
            b_top_page = b_metas[0].get("page_number")
            
        b_class = "TN" if not b_predicted and not expected else \
                  "TP" if b_predicted and expected else \
                  "FP" if b_predicted and not expected else "FN"
        metrics["baseline"][b_class] += 1
        
        # --- HYBRID ---
        h_res = hybrid.search(question=q, top_k=3)
        h_docs = h_res.get("documents", [[]])[0]
        h_metas = h_res.get("metadatas", [[]])[0]
        h_dists = h_res.get("distances", [[]])[0]
        
        h_predicted = False
        h_best_dist = None
        h_top_source = None
        h_top_page = None
        if h_docs:
            h_best_dist = min(h_dists)
            h_predicted = h_best_dist <= threshold
            h_top_source = h_metas[0].get("source")
            h_top_page = h_metas[0].get("page_number")
            
        h_class = "TN" if not h_predicted and not expected else \
                  "TP" if h_predicted and expected else \
                  "FP" if h_predicted and not expected else "FN"
        metrics["hybrid"][h_class] += 1
        
        # --- HYBRID + RERANKER ---
        # Fetch top 15 from Hybrid for the reranker
        hr_res = hybrid.search(question=q, top_k=15)
        hr_docs = hr_res.get("documents", [[]])[0]
        hr_metas = hr_res.get("metadatas", [[]])[0]
        hr_dists = hr_res.get("distances", [[]])[0]
        
        hr_predicted = False
        hr_best_dist = None
        hr_top_source = None
        hr_top_page = None
        hr_class = "FN"
        
        if hr_docs:
            rr_res = reranker.rerank(
                query=q,
                documents=hr_docs,
                metadatas=hr_metas,
                distances=hr_dists,
                top_k=3
            )
            rr_docs = rr_res.get("documents", [[]])[0]
            rr_metas = rr_res.get("metadatas", [[]])[0]
            rr_dists = rr_res.get("distances", [[]])[0]
            
            hr_best_dist = min(rr_dists)
            hr_predicted = hr_best_dist <= threshold
            hr_top_source = rr_metas[0].get("source")
            hr_top_page = rr_metas[0].get("page_number")
            
        hr_class = "TN" if not hr_predicted and not expected else \
                   "TP" if hr_predicted and expected else \
                   "FP" if hr_predicted and not expected else "FN"
        metrics["hybrid_reranked"][hr_class] += 1
        
        # Compare Hybrid to Hybrid+Reranker (since we already know Baseline vs Hybrid)
        changed = False
        diff_reason = []
        if h_class != hr_class:
            changed = True
            diff_reason.append(f"Classification changed from {h_class} to {hr_class}")
        if h_top_source != hr_top_source or h_top_page != hr_top_page:
            changed = True
            diff_reason.append(f"Top source changed: {h_top_source} p.{h_top_page} -> {hr_top_source} p.{hr_top_page}")
        elif h_docs and rr_docs and h_docs[0] != rr_docs[0]:
            changed = True
            diff_reason.append("Top chunk text changed (same page/source)")
            
        if changed:
            changed_questions.append({
                "question": q,
                "reasons": diff_reason,
                "hybrid_class": h_class,
                "hybrid_reranked_class": hr_class
            })
            
    print("=== METRICS ===")
    print(json.dumps(metrics, indent=2))
    print("\n=== CHANGED QUESTIONS ===")
    print(json.dumps(changed_questions, indent=2))

if __name__ == "__main__":
    run_comparison()
