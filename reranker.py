
from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self):
        # Load a model optimized for MS MARCO
        self.model = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    def rerank(self, query, documents, top_k=5):
        # Prepare pairs: [[query, doc1], [query, doc2]...]
        pairs = [[query, doc] for doc in documents]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Sort and filter
        results = sorted(zip(documents, scores), key=lambda x: x[1], reverse=True)
        return [doc for doc, score in results[:top_k]]