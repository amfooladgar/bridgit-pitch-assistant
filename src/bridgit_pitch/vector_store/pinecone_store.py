from typing import Any, Dict, List, Optional
from pinecone import Pinecone, ServerlessSpec
from bridgit_pitch.vector_store.base import VectorStore
from bridgit_pitch.models import Doc, Hit
from bridgit_pitch.config import settings
from bridgit_pitch.embeddings import Embedder


PUBLIC = "public_examples"
PRIVATE = "bridgit_profiles"


class PineconeStore(VectorStore):
    def __init__(self) -> None:
        if not settings.PINECONE_API_KEY:
            raise RuntimeError("PINECONE_API_KEY not set")

        # initialize client
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = settings.PINECONE_INDEX_NAME
        self._ensure_index()
        self.idx = self.pc.Index(self.index_name)
        self.embedder = Embedder()

    def _ensure_index(self) -> None:
        # check if index exists
        existing = [i["name"] for i in self.pc.list_indexes()]
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=1536,  # match embedding dimension
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.PINECONE_CLOUD, region=settings.PINECONE_REGION),
            )

    def upsert_public(self, docs: List[Doc]) -> None:
        self._upsert(docs, namespace=PUBLIC)

    def upsert_private(self, docs: List[Doc]) -> None:
        self._upsert(docs, namespace=PRIVATE)

    def _upsert(self, docs: List[Doc], namespace: str) -> None:
        if not docs:
            return
        vecs = self.embedder.embed([d.text for d in docs])
        items = []
        for d, v in zip(docs, vecs):
            meta = self._sanitize_metadata({**(d.metadata or {}), "text": d.text}, namespace)
            items.append({"id": d.id, "values": v, "metadata": meta})
        self.idx.upsert(vectors=items, namespace=namespace)

    def query_public(self, query_text: str, k: int, where: Optional[Dict[str, Any]] = None) -> List[Hit]:
        return self._query(query_text, k, namespace=PUBLIC, where=where)

    def query_private(self, query_text: str, k: int, user_id: Optional[str] = None) -> List[Hit]:
        filt = {"user_id": {"$eq": user_id}} if user_id else None
        return self._query(query_text, k, namespace=PRIVATE, where=filt)

    def _query(self, query_text: str, k: int, namespace: str, where=None) -> List[Hit]:
        qv = self.embedder.embed([query_text])[0]
        res = self.idx.query(
            vector=qv,
            top_k=k,
            namespace=namespace,
            filter=where or {},
            include_metadata=True,  # ✅ force metadata to be returned
        )

        hits: List[Hit] = []
        for m in res.matches or []:
            metadata = m.metadata or {}  # ✅ ensure dict, not None
            hits.append(
                Hit(
                    doc=Doc(
                        id=m.id,
                        text=metadata.get("text", ""),
                        metadata=metadata,
                    ),
                    score=float(m.score),
                )
            )
        return hits

    def _sanitize_metadata(self, meta: dict, namespace: str) -> dict:
        meta = meta or {}
        cleaned = {
            "text": meta.get("text", ""),
            "source_file": meta.get("source_file", "unknown"),
            "sector": meta.get("sector", "General"),
            "type": "private" if namespace == PRIVATE else "public",
        }
        if namespace == PRIVATE:
            if "user_id" in meta:
                cleaned["user_id"] = meta["user_id"]
            if "goal" in meta:
                cleaned["goal"] = meta["goal"]
            if "skills" in meta:
                cleaned["skills"] = meta["skills"]
        return cleaned

