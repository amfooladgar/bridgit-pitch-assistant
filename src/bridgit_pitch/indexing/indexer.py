from pathlib import Path
from typing import List
from bridgit_pitch.config import settings
from bridgit_pitch.vector_store.base import VectorStore
from bridgit_pitch.vector_store.chroma_store import ChromaStore
from bridgit_pitch.vector_store.pinecone_store import PineconeStore
from bridgit_pitch.indexing.ingest import load_public_from_csv, load_private_from_jsonl
from bridgit_pitch.models import Doc


def get_store() -> VectorStore:
    if settings.VECTOR_BACKEND.lower() == "pinecone":
        return PineconeStore()
    return ChromaStore()


def index_all(data_root: Path) -> None:
    store = get_store()

    # Public
    public_docs: List[Doc] = []
    for p in (data_root / "public").glob("*.csv"):
        public_docs.extend(load_public_from_csv(p))
    store.upsert_public(public_docs)

    # Private
    private_docs: List[Doc] = []
    for p in (data_root / "private").glob("*.jsonl"):
        private_docs.extend(load_private_from_jsonl(p))
    store.upsert_private(private_docs)

    print(f"✅ Indexed {len(public_docs)} public and {len(private_docs)} private docs.")
