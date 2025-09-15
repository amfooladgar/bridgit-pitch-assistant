import os
import csv
import json
from pathlib import Path
from typing import List
from bridgit_pitch.models import Doc

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_public() -> List[Doc]:
    """Load all CSV files in data/public into Doc objects."""
    public_dir = DATA_DIR / "public"
    docs: List[Doc] = []
    if not public_dir.exists():
        print(f"⚠️ No public data folder found at {public_dir}")
        return docs

    for file in public_dir.glob("*.csv"):
        with open(file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                docs.append(
                    Doc(
                        id=row.get("id") or f"{file.stem}-{len(docs)}",
                        text=row.get("text", ""),
                        metadata={
                            "type": row.get("type", "unknown"),
                            "sector": row.get("sector", "General"),
                            "source_file": file.name,
                        },
                    )
                )
    return docs
def load_private() -> List[Doc]:
    """Load JSONL files from data/private into Doc objects.
    Expands sector × goals into multiple docs per user.
    """
    private_dir = DATA_DIR / "private"
    docs: List[Doc] = []
    if not private_dir.exists():
        print(f"⚠️ No private data folder found at {private_dir}")
        return docs

    for file in private_dir.glob("*.jsonl"):
        with open(file, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"⚠️ Skipped line {i} in {file.name}: {e}")
                    continue

                user_id = obj.get("user_id")
                text = obj.get("text", "")
                skills = obj.get("skills", [])

                # normalize sector into a list
                sector_val = obj.get("sector")
                if isinstance(sector_val, list):
                    sectors = sector_val
                elif isinstance(sector_val, str):
                    sectors = [sector_val]
                else:
                    sectors = ["General"]

                goals = obj.get("goals", [])

                # expand every sector × goal pair
                for sector in sectors:
                    if goals:
                        for goal in goals:
                            doc_id = f"{user_id}_{sector}_{goal}".replace(" ", "_")
                            docs.append(
                                Doc(
                                    id=doc_id,
                                    text=text,
                                    metadata=_clean_metadata({
                                        "user_id": user_id,
                                        "sector": sector,
                                        "goal": goal,
                                        "skills": skills,
                                        "source_file": file.name,
                                        "type": "private",
                                    }),
                                )
                            )
                    else:
                        doc_id = f"{user_id}_{sector}".replace(" ", "_")
                        docs.append(
                            Doc(
                                id=doc_id,
                                text=text,
                                metadata=_clean_metadata({
                                    "user_id": user_id,
                                    "sector": sector,
                                    "skills": skills,
                                    "source_file": file.name,
                                    "type": "private",
                                }),
                            )
                        )
    print(f"📦 Loaded {len(docs)} private docs")
    return docs




def _clean_metadata(meta: dict) -> dict:
    """Remove None values so Pinecone accepts metadata."""
    return {k: v for k, v in meta.items() if v is not None}

