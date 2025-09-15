from bridgit_pitch.models import UserContext
from bridgit_pitch.rag.retriever import DualRetriever
from bridgit_pitch.rag.generator import PitchGenerator


class PitchService:
    def __init__(self) -> None:
        self.retriever = DualRetriever()
        self.generator = PitchGenerator()

    def draft(self, ctx: UserContext) -> dict:
        print("🔎 PitchService.draft() called")
        print(f"  User ID: {ctx.user_id}")
        print(f"  Goal: {ctx.goal}")
        print(f"  Sector: {ctx.sector}")

        # 1. Retrieve
        hits = self.retriever.retrieve(
            query=ctx.goal,
            user_id=ctx.user_id,
            sector=ctx.sector,
        )
        print(f"  Retrieved {len(hits)} hits")
        for i, h in enumerate(hits, start=1):
            print(f"    Hit {i}: id={h.doc.id}, score={h.score:.4f}")
            print(f"      text={h.doc.text[:80]}{'...' if len(h.doc.text) > 80 else ''}")
            print(f"      metadata={h.doc.metadata}")

        # 2. Generate
        pitch = self.generator.generate(ctx, hits)
        print(f"📝 Generated pitch: {pitch[:120]}{'...' if len(pitch) > 120 else ''}")

        # 3. Build response
        return {
            "pitch": pitch,
            "used_example_ids": [h.doc.id for h in hits],
            "source_breakdown": [
                f"{h.doc.id} | {h.doc.metadata.get('sector')} | {h.doc.metadata.get('goal')}"
                for h in hits
            ] if hits else ["⚠️ No retrieval results"],
        }
