"""
Rebuild both public and private indexes in Pinecone.
Deletes existing index (if found), recreates it, and re-ingests documents.
Also verifies index stats after upserts.
"""

from pinecone import Pinecone, ServerlessSpec
from bridgit_pitch.indexing.loader import load_public, load_private
from bridgit_pitch.config import settings
from bridgit_pitch.vector_store.pinecone_store import PineconeStore


def reindex(drop_first: bool = True):
    if not settings.PINECONE_API_KEY:
        raise RuntimeError("PINECONE_API_KEY not set")

    pc = Pinecone(api_key=settings.PINECONE_API_KEY)

    # Always drop old index to avoid stale state
    if drop_first:
        existing = [i["name"] for i in pc.list_indexes()]
        if settings.PINECONE_INDEX_NAME in existing:
            print(f"🗑 Deleting old index: {settings.PINECONE_INDEX_NAME}")
            pc.delete_index(settings.PINECONE_INDEX_NAME)

    # Recreate index fresh
    print(f"📦 Creating new index: {settings.PINECONE_INDEX_NAME}")
    pc.create_index(
        name=settings.PINECONE_INDEX_NAME,
        dimension=1536,  # match OpenAI embedding size
        metric="cosine",
        spec=ServerlessSpec(
            cloud=settings.PINECONE_CLOUD,
            region=settings.PINECONE_REGION,
        ),
    )

    # Upsert using wrapper
    store = PineconeStore()

    public_docs = load_public()
    store.upsert_public(public_docs)
    print(f"✅ Upserted {len(public_docs)} public documents")

    private_docs = load_private()
    store.upsert_private(private_docs)
    print(f"✅ Upserted {len(private_docs)} private documents")

    # 🔎 Verify with stats
    stats = store.pc.describe_index(settings.PINECONE_INDEX_NAME)
    print("📊 Index stats:", stats)


if __name__ == "__main__":
    reindex()
