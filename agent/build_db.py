"""Build the route-tagged ChromaDB lore index on CPU.

Forces the local embedding model (all-MiniLM-L6-v2) onto CPU so GPU VRAM stays
dedicated to LLM inference.

Usage:
    python agent/build_db.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
KB_DIR = HERE / "knowledge_base"
DB_DIR = HERE / "chroma_db"
STATUS_FILE = HERE / "status.json"


def ensure_sample_kb() -> None:
    """Create minimal sample markdown lore files if knowledge_base/ is empty."""
    KB_DIR.mkdir(parents=True, exist_ok=True)
    if any(KB_DIR.iterdir()):
        return

    (KB_DIR / "relationships.md").write_text(
        "Kazari: Board chair of the academy who oversees the shared student residence.\n"
        "Yuzu: Energetic housemate who frequently misplaces her notes and relies on Minato's organisation.\n"
        "Hinata: Quiet housemate interested in model engineering and afternoon tea.\n",
        encoding="utf-8",
    )
    (KB_DIR / "rules.md").write_text(
        "Minato manages daily cooking, grocery planning, and household schedules for the residence.\n",
        encoding="utf-8",
    )
    if not STATUS_FILE.exists():
        STATUS_FILE.write_text(
            json.dumps(
                {
                    "location": "Residence Kitchen",
                    "current_outfit": "Casual apron",
                    "time_of_day": "Afternoon",
                    "current_route": "common",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def tag_route(source_path: str) -> str:
    """Infer storyline route metadata from source filename."""
    s = (source_path or "").lower()
    for name in ("kazari", "yuzu", "hinata"):
        if f"route_{name}" in s:
            return name
    return "common"


def main() -> None:
    from langchain_chroma import Chroma
    from langchain_community.document_loaders import DirectoryLoader, TextLoader
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    ensure_sample_kb()

    loader = DirectoryLoader(
        str(KB_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = splitter.split_documents(documents)

    for doc in docs:
        doc.metadata["route"] = tag_route(doc.metadata.get("source", ""))

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
    Chroma.from_documents(docs, embeddings, persist_directory=str(DB_DIR))
    print(f"Indexed {len(docs)} chunks into {DB_DIR}")


if __name__ == "__main__":
    main()
