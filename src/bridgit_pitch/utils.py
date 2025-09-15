import re
from typing import Optional


def sanitize_text(text: Optional[str], max_len: int = 1000) -> str:
    s = re.sub(r"\s+", " ", (text or "").strip())
    return s[:max_len]
