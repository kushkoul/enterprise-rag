import logging
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)

class HybridRetriever:
    """
    Combines dense vector search (Chroma) with sparse lexical search (BM25)
    using Reciprocal Rank Fusion (RRF).
    """

    def __init__(self, vector_store, embedder, rrf_k: int = 60):
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        
        self.bm25 = None
        self.corpus_ids = []
        self.corpus_docs = []
        self.corpus_metadatas = []
        
        self._initialize_bm25()

    def _tokenize(self, text: str) -> list[str]:
        # Simple whitespace tokenization. 
        # In a more advanced version, we'd use NLTK or spacy.
        return text.lower().split()

    def _initialize_bm25(self):
        logger.info("Initializing BM25 index...")
        data = self.vector_store.get_all()
        
        if not data or not data.get("documents"):
            logger.warning("No documents found in VectorStore. BM25 index is empty.")
            return
            
        self.corpus_ids = data["ids"]
        self.corpus_docs = data["documents"]
        self.corpus_metadatas = data["metadatas"]
        
        tokenized_corpus = [self._tokenize(doc) for doc in self.corpus_docs]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 index built with {len(self.corpus_docs)} documents.")

    def search(self, question: str, top_k: int = 5) -> dict:
        """
        Search using both Semantic and BM25, then fuse with RRF.
        Returns the original semantic 'distances' for thresholding.
        """
        if not self.bm25:
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}

        # 1. Semantic Search
        query_embedding = self.embedder.embed_text(question)
        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k * 2 # Fetch more for better overlap
        )
        
        semantic_ids = semantic_results.get("ids", [[]])[0]
        semantic_distances = semantic_results.get("distances", [[]])[0]
        dist_map = dict(zip(semantic_ids, semantic_distances))
        
        # 2. BM25 Search
        tokenized_query = self._tokenize(question)
        bm25_scores = self.bm25.get_scores(tokenized_query)
        
        top_bm25_indices = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True
        )[:top_k]
        
        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        
        # Add semantic rank scores
        for rank, doc_id in enumerate(semantic_ids):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)
            
        # Add BM25 rank scores
        for rank, idx in enumerate(top_bm25_indices):
            doc_id = self.corpus_ids[idx]
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank + 1)
            
        # Sort by best RRF score
        sorted_rrf = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        final_docs = []
        final_metas = []
        final_distances = []
        
        for doc_id, score in sorted_rrf:
            idx = self.corpus_ids.index(doc_id)
            final_docs.append(self.corpus_docs[idx])
            final_metas.append(self.corpus_metadatas[idx])
            # If the doc wasn't found in top semantic results, assign a high distance (e.g., 2.0)
            final_distances.append(dist_map.get(doc_id, 2.0))
            
        return {
            "documents": [final_docs[:top_k]],
            "metadatas": [final_metas[:top_k]],
            "distances": [final_distances[:top_k]]
        }
