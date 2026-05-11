# vectorstore.py — TF-IDF similarity search
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pickle, os

class VectorStore:
    def __init__(self):
        self.chunks = []
        self.vectorizer = TfidfVectorizer(
            stop_words="english", max_features=10000, ngram_range=(1, 2)
        )
        self.matrix = None

    def add_chunks(self, chunks: list[dict]):
        self.chunks.extend(chunks)
        texts = [c["text"] for c in self.chunks]
        self.matrix = self.vectorizer.fit_transform(texts)

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if self.matrix is None or not self.chunks:
            return []
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        top_indices = np.argsort(scores)[::-1][:top_k]
        # Return top results regardless of score — always return something
        results = []
        for i in top_indices:
            results.append({**self.chunks[i], "score": float(scores[i])})
        return results

    def clear(self):
        self.chunks = []
        self.matrix = None
        self.vectorizer = TfidfVectorizer(
            stop_words="english", max_features=10000, ngram_range=(1, 2)
        )

    def get_sources(self) -> list[str]:
        return list(set(c["source"] for c in self.chunks))

    def get_stats(self) -> dict:
        return {"total_chunks": len(self.chunks), "sources": self.get_sources()}
