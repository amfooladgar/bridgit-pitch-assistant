from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple
from bridgit_pitch.models import Doc, Hit


class VectorStore(ABC):
    @abstractmethod
    def upsert_public(self, docs: List[Doc]) -> None: ...
    @abstractmethod
    def upsert_private(self, docs: List[Doc]) -> None: ...
    @abstractmethod
    def query_public(self, query_text: str, k: int, where: Optional[Dict[str, Any]] = None) -> List[Hit]: ...
    @abstractmethod
    def query_private(self, query_text: str, k: int, user_id: Optional[str] = None) -> List[Hit]: ...
