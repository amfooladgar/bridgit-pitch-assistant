from typing import Any, Dict, List, Optional
import chromadb
from chromadb.utils import embedding_functions
from bridgit_pitch.vector_store.base import VectorStore
from bridgit_pitch.models import Doc, Hit
from bridgit_pitch.config import settings


PUBLIC = "public_examples"
PRIVATE = "bridgit_profiles"


class ChromaStore(VectorStore):
    def __init__(self) -> None:
        self.client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self.ef = embedding_functions.OpenAIEmbeddingFunction(
            api_key=settings.OPENAI_API_KEY,
            model_name=settings.EMBEDDING_MODEL,
        )
        # create or get
        self.pub = self._get_or_create(PUBLIC)
        self.priv = self._get_or_create(PRIVATE)

    def _get_or_create(self, name: str):
        try:
            return self.client.get_collection(name)
        except Exception:
            return self.client.create_collection(name, embedding_function=self.ef)

    def upsert_public(self, docs: List[Doc]) -> None:
        if not docs: return
        self.pub.upsert(
            ids=[d.id for d in docs],
            documents=[d.text for d in docs],
            metadatas=[d.metadata for d in docs],
        )

    def upsert_private(self, docs: List[Doc]) -> None:
        if not docs: return
        self.priv.upsert(
            ids=[d.id for d in docs],
            documents=[d.text for d in docs],
            metadatas=[d.metadata for d in docs],
        )

    def query_public(self, query_text: str, k: int, where: Optional[Dict[str, Any]] = None) -> List[Hit]:
        res = self.pub.query(query_texts=[query_text], n_results=k, where=where or {})
        return _pack_chroma_hits(res)

    def query_private(self, query_text: str, k: int, user_id: Optional[str] = None) -> List[Hit]:
        where = {"user_id": user_id} if user_id else {}
        res = self.priv.query(query_texts=[query_text], n_results=k, where=where)
        return _pack_chroma_hits(res)


def _pack_chroma_hits(res) -> List[Hit]:
    hits: List[Hit] = []
    if not res or not res.get("documents"): return hits
    docs, metas, dists, ids = res["documents"][0], res["metadatas"][0], res["distances"][0], res["ids"][0]
    for _id, txt, meta, dist in zip(ids, docs, metas, dists):
        hits.append(Hit(doc=Doc(id=_id, text=txt, metadata=meta), score=float(dist)))  # lower is better
    return hits
