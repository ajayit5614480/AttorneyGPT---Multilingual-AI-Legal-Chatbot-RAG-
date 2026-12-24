from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List

import faiss
import numpy as np


@dataclass
class RetrievedDocument:
    document_id: str
    chunk_id: str
    title: str
    content: str
    similarity_score: float
    authority_score: float
    jurisdiction: str
    document_type: str
    citation: str


class DocumentRetriever:
    def __init__(self, vector_dimension: int = 384):
        self.vector_dimension = vector_dimension
        self.index = faiss.IndexFlatIP(vector_dimension)
        self.document_metadata = []
        self.authority_weights = {
            "statute": 1.0,
            "constitution": 1.0,
            "regulation": 0.9,
            "case_law_supreme": 0.95,
            "case_law_high": 0.85,
            "case_law_district": 0.70,
            "legal_commentary": 0.60,
            "journal_article": 0.50,
        }
        self.temporal_decay = 0.95

    def add_documents(
        self, embeddings: List[np.ndarray], metadata: List[Dict]
    ) -> None:
        if not embeddings:
            return
        if len(embeddings) != len(metadata):
            raise ValueError("Embeddings and metadata must contain the same number of items")
        embedding_matrix = np.vstack(embeddings).astype(np.float32)
        faiss.normalize_L2(embedding_matrix)
        self.index.add(embedding_matrix)
        self.document_metadata.extend(metadata)

    def search(
        self,
        query_embedding: np.ndarray,
        jurisdiction: str = None,
        domain: str = None,
        top_k: int = 10,
    ) -> List[RetrievedDocument]:
        if self.index.ntotal == 0:
            return []
        query_embedding = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query_embedding)
        similarities, indices = self.index.search(
            query_embedding, min(top_k * 2, self.index.ntotal)
        )
        candidates = []
        for idx, score in zip(indices[0], similarities[0]):
            if idx >= 0 and idx < len(self.document_metadata):
                metadata = self.document_metadata[idx]
                if jurisdiction and metadata.get("jurisdiction") != jurisdiction:
                    continue
                if domain and metadata.get("legal_domain") != domain:
                    continue
                candidates.append(
                    {
                        "metadata": metadata,
                        "similarity_score": float(score),
                        "index": idx,
                    }
                )
        ranked = self._rank_documents(candidates)
        return ranked[:top_k]

    def _rank_documents(
        self, candidates: List[Dict]
    ) -> List[RetrievedDocument]:
        current_year = datetime.now().year
        for candidate in candidates:
            metadata = candidate["metadata"]
            similarity = candidate["similarity_score"]
            doc_type = metadata.get("document_type", "unknown")
            authority = self.authority_weights.get(doc_type, 0.5)
            doc_year = metadata.get("year")
            years_old = max(current_year - doc_year, 0) if doc_year else 0
            temporal = self.temporal_decay ** years_old
            citations = metadata.get("citation_count", 0)
            citation_score = min(citations / 1000, 1.0) if citations else 0.5
            weights = {
                "similarity": 0.50,
                "authority": 0.25,
                "temporal": 0.15,
                "citation": 0.10,
            }
            candidate["hybrid_score"] = (
                weights["similarity"] * similarity
                + weights["authority"] * authority
                + weights["temporal"] * temporal
                + weights["citation"] * citation_score
            )

        candidates.sort(key=lambda candidate: candidate["hybrid_score"], reverse=True)
        results = []
        for candidate in candidates:
            metadata = candidate["metadata"]
            results.append(
                RetrievedDocument(
                    document_id=metadata.get("document_id", ""),
                    chunk_id=metadata.get("chunk_id", ""),
                    title=metadata.get("title", ""),
                    content=metadata.get("content", ""),
                    similarity_score=candidate["similarity_score"],
                    authority_score=candidate["hybrid_score"],
                    jurisdiction=metadata.get("jurisdiction", ""),
                    document_type=metadata.get("document_type", ""),
                    citation=metadata.get("citation", ""),
                )
            )
        return results

    def hybrid_search(
        self,
        query_embedding: np.ndarray,
        keyword_weights: Dict[str, float],
        jurisdiction: str = None,
        top_k: int = 10,
    ) -> List[RetrievedDocument]:
        semantic_results = self.search(
            query_embedding, jurisdiction, None, top_k * 2
        )
        for result in semantic_results:
            keyword_score = 0.0
            for keyword, weight in keyword_weights.items():
                if keyword.lower() in result.content.lower():
                    keyword_score += weight
                if keyword.lower() in result.title.lower():
                    keyword_score += weight * 2
            result.similarity_score = (
                0.6 * result.similarity_score + 0.4 * min(keyword_score, 1.0)
            )
        semantic_results.sort(
            key=lambda result: result.similarity_score, reverse=True
        )
        return semantic_results[:top_k]
