from pathlib import Path
from typing import List
from openai import OpenAI
from bridgit_pitch.config import settings
from bridgit_pitch.models import UserContext, Hit


class PitchGenerator:
    def __init__(self) -> None:
        self.model = settings.GENERATION_MODEL
        self.prompt_tpl = Path(__file__).resolve().parents[2] / "templates" / "pitch_prompt.txt"

        # Only init OpenAI if API key exists
        self.client = None
        if settings.OPENAI_API_KEY:
            self.client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def _format_example(self, hit: Hit) -> str:
        """Format one example with both text + metadata for richer context."""
        parts = []
        if hit.doc.text:
            parts.append(hit.doc.text.strip())
        if "sector" in hit.doc.metadata:
            parts.append(f"(sector: {hit.doc.metadata['sector']})")
        if "type" in hit.doc.metadata:
            parts.append(f"(type: {hit.doc.metadata['type']})")
        if "source_file" in hit.doc.metadata:
            parts.append(f"[from {hit.doc.metadata['source_file']}]")
        return " ".join(parts)

    def _render(self, ctx: UserContext, examples: List[str]) -> str:
        tpl = self.prompt_tpl.read_text(encoding="utf-8")
        return tpl.format(
            name=ctx.name,
            role=ctx.role,
            skills=", ".join(ctx.skills) if ctx.skills else "N/A",
            goal=ctx.goal,
            sector=ctx.sector or "General",
            event=ctx.event or "this event",
            length=ctx.length,
            style=ctx.style,
            examples_block="\n".join(f"- {e}" for e in examples if e),
        )

    def generate(self, ctx: UserContext, hits: List[Hit]) -> str:
        examples = [self._format_example(h) for h in hits]
        prompt = self._render(ctx, examples)

        if not self.client:
            # fallback mode for dev/test without OpenAI key
            return f"[MOCK PITCH] {ctx.name}, {ctx.role}, goal={ctx.goal}, style={ctx.style}"

        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
        )
        return resp.choices[0].message.content.strip()
