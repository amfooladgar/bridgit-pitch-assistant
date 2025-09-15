"""
Quick script to test Pinecone retrieval outside of the API.
Uses both public examples (from CSV) and private user profiles (from JSONL).
Also verifies index stats before querying. Supports raw debug dumps.
"""

from bridgit_pitch.vector_store.pinecone_store import PineconeStore
from bridgit_pitch.config import settings


def pretty_print_hits(hits, title: str, debug: bool = False, raw: dict = None):
    print(f"=== {title} ===")
    if not hits:
        print("⚠️ No results\n")
        if debug and raw:
            print("📜 Raw Pinecone response:", raw, "\n")
        return

    for h in hits:
        meta = h.doc.metadata or {}
        print(f"- ID: {h.doc.id}")
        print(f"  Score: {h.score:.4f}")
        print(f"  Text: {h.doc.text[:120]}{'...' if len(h.doc.text) > 120 else ''}")
        print(f"  Sector: {meta.get('sector')}")
        print(f"  Type: {meta.get('type')}")
        print(f"  Source: {meta.get('source_file')}")
        if "user_id" in meta:
            print(f"  User ID: {meta.get('user_id')}")
        if "goal" in meta:
            print(f"  Goal: {meta.get('goal')}")
        if "skills" in meta:
            skills = meta.get("skills", [])
            print(f"  Skills: {', '.join(skills)}")
        print()

    if debug and raw:
        print("📜 Raw Pinecone response:")
        print(raw)
        print()


def test_retrieval(debug: bool = False):
    store = PineconeStore()

    # 🔎 sanity check: show index stats before querying
    stats = store.pc.describe_index(settings.PINECONE_INDEX_NAME)
    print("📊 Index Stats:", stats, "\n")

    query = "connect with healthtech investors"
    user_id = "u_ali"
    k = 3

    print(f"🔍 Query: {query}")
    print(f"👤 User ID: {user_id}\n")

    # Public retrieval
    raw_pub = store.idx.query(
        vector=store.embedder.embed([query])[0],
        top_k=k,
        namespace="public_examples",
        filter={"sector": {"$eq": "HealthTech"}},
        include_metadata=True,
    )
    pub_hits = store.query_public(query, k=k, where={"sector": {"$eq": "HealthTech"}})
    pretty_print_hits(pub_hits, "Public Hits", debug=debug, raw=raw_pub.to_dict())

    # Private retrieval
    raw_priv = store.idx.query(
        vector=store.embedder.embed([query])[0],
        top_k=k,
        namespace="bridgit_profiles",
        filter={"user_id": {"$eq": user_id}},
        include_metadata=True,
    )
    priv_hits = store.query_private(query, k=k, user_id=user_id)
    pretty_print_hits(priv_hits, "Private Hits", debug=debug, raw=raw_priv.to_dict())


if __name__ == "__main__":
    # Pass debug=True to see raw Pinecone responses
    test_retrieval(debug=True)
