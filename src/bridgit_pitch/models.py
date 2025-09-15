from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class Doc:
    id: str
    text: str
    metadata: Dict[str, Any]


@dataclass
class Hit:
    doc: Doc
    score: float  # lower is better for cosine distances (chroma); higher better for pinecone scores


@dataclass
class UserContext:
    user_id: str
    name: str
    role: str
    skills: List[str]
    goal: str
    sector: str = ""
    event: str = ""
    length: str = "20s"
    style: str = "confident"
