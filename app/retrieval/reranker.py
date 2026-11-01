import logging
from typing import List, Dict, Any

from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        logger.info(f"Loading CrossEncoder model: {model_name}")
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        documents: List[str],
        metadatas: List[Dict[str, Any]],
        distances: List[float],
        top_k: int = 3
    ) -> dict:
        """
        Reranks the retrieved documents using the CrossEncoder model.
        Returns the reordered documents, metadatas, distances, and new cross-encoder scores.
        """
        if not documents:
            return {
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
                "scores": [[]]
            }

        # Format input pairs for the cross-encoder
        pairs = [[query, doc] for doc in documents]
        
        # Get raw logits from the cross encoder
        scores = self.model.predict(pairs)
        
        # Sort indices by score descending (higher is better)
        sorted_indices = sorted(range(len(scores)), key=lambda k: scores[k], reverse=True)
        
        # Keep only the top_k
        top_indices = sorted_indices[:top_k]
        
        reordered_docs = [documents[i] for i in top_indices]
        reordered_metas = [metadatas[i] for i in top_indices]
        reordered_dists = [distances[i] for i in top_indices]
        reordered_scores = [scores[i] for i in top_indices]

        return {
            "documents": [reordered_docs],
            "metadatas": [reordered_metas],
            "distances": [reordered_dists],
            "scores": [reordered_scores]
        }
