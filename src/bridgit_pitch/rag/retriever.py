from typing import List, Optional
from bridgit_pitch.config import settings
from bridgit_pitch.vector_store.base import VectorStore
from bridgit_pitch.indexing.indexer import get_store
from bridgit_pitch.models import Hit


class DualRetriever:
    def __init__(self, store: Optional[VectorStore] = None) -> None:
        self.store = store or get_store()
        self.k_pub = settings.K_PUBLIC
        self.k_priv = settings.K_PRIVATE
        self.top_k = settings.TOP_K

    def retrieve(self, query: str, user_id: str, sector: Optional[str]) -> List[Hit]:
        pub_hits = self.store.query_public(query, k=self.k_pub, where={"sector": {"$eq": sector.lower()}} if sector else None)
        priv_hits = self.store.query_private(query, k=self.k_priv, user_id=user_id)
        all_hits = pub_hits + priv_hits
        # Simple rerank: sort ascending by score (works for chroma distances; for pinecone score, reverse)
        if settings.VECTOR_BACKEND.lower() == "pinecone":
            all_hits.sort(key=lambda h: h.score, reverse=True)
        else:
            all_hits.sort(key=lambda h: h.score)
        return all_hits[: self.top_k]
