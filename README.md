# Bridgit Pitch Assistant (Dual-index RAG)

- Public index (style/templates) + Private index (user profiles/interactions)
- FastAPI endpoint `/pitch` drafts 1-liner/20s/30s pitches in chosen style
- Swap vector backends via `VECTOR_BACKEND` (chroma|pinecone)

## Run
```bash
uv add fastapi "uvicorn[standard]" pydantic pydantic-settings python-dotenv openai chromadb pinecone-client typer
cp .env.example .env  # and edit it
uv run python scripts/reindex.py
uv run uvicorn bridgit_pitch.api.app:app --reload --port 8000
```


# 0) Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# 1) Init the project
mkdir bridgit-pitch-assistant && cd bridgit-pitch-assistant
uv init --package

# 2) Replace the generated files with the ones below (pyproject.toml, src/*, etc.)
#    Copy all code blocks into matching files/paths.

# 3) Add deps
uv add fastapi "uvicorn[standard]" pydantic pydantic-settings python-dotenv \
       openai chromadb pinecone-client typer

# 4) Optional (dev): testing & linting
uv add --dev pytest ruff

# 5) Environment
cp .env.example .env
# edit .env with your keys

# 6) Build vectors (index data)
uv run python scripts/reindex.py

# 7) Run API
uv run uvicorn bridgit_pitch.api.app:app --reload --port 8000

# 8) Test
uv run python scripts/demo_request.py
