import csv
import json
from pathlib import Path
from typing import List
from bridgit_pitch.models import Doc
from bridgit_pitch.utils import sanitize_text


def load_public_from_csv(path: Path) -> List[Doc]:
    docs: List[Doc] = []
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            docs.append(Doc(
                id=row["id"],
                text=sanitize_text(row["text"]),
                metadata={"source":"public","type":row.get("type",""),"sector":row.get("sector",""),"style":"concise"},
            ))
    return docs


def load_private_from_jsonl(path: Path) -> List[Doc]:
    docs: List[Doc] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            txt = sanitize_text(obj.get("text",""))
            if not txt:
                continue
            docs.append(Doc(
                id=f'{obj.get("user_id","")}_{obj.get("type","doc")}',
                text=txt,
                metadata={
                    "source":"bridgit",
                    "user_id":obj.get("user_id",""),
                    "type":obj.get("type",""),
                    "sectors":obj.get("sectors",[]),
                    "skills":obj.get("skills",[]),
                    "goals":obj.get("goals",[]),
                    "timestamp":obj.get("timestamp",""),
                },
            ))
    return docs
