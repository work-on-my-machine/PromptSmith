from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from promptsmith.config import PROJECT_ROOT, get_settings


KNOWLEDGE_PATH = PROJECT_ROOT / "knowledge_base.json"
COLLECTION_NAME = "promptsmith_guidance"


@lru_cache(maxsize=2)
def _load_encoder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def _load_knowledge() -> list[dict[str, str]]:
    with KNOWLEDGE_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)
    if not records:
        raise ValueError("The knowledge base is empty.")
    return records


@lru_cache(maxsize=2)
def _collection():
    settings = get_settings()
    settings.chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "knowledge_version": "1"},
    )

    # Upsert keeps the local index aligned with the versioned JSON source.
    records = _load_knowledge()
    encoder = _load_encoder(settings.embedding_model)
    embeddings = encoder.encode_document(
        [record["text"] for record in records], normalize_embeddings=True
    ).tolist()
    collection.upsert(
        ids=[record["id"] for record in records],
        documents=[record["text"] for record in records],
        metadatas=[
            {
                "domain": record["domain"],
                "title": record["title"],
                "category": record["category"],
                "source": record["source"],
            }
            for record in records
        ],
        embeddings=embeddings,
    )
    return collection, encoder


def retrieve(task: str, domain: str, top_k: int | None = None) -> tuple[list[dict[str, Any]], float]:
    """Return relevant guidance and retrieval latency in milliseconds."""
    settings = get_settings()
    collection, encoder = _collection()
    started = time.perf_counter()
    query = f"{domain} task: {task.strip()}"
    query_embedding = encoder.encode_query([query], normalize_embeddings=True).tolist()

    result = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k or settings.top_k,
        where={"domain": domain},
        include=["documents", "metadatas", "distances"],
    )
    elapsed_ms = (time.perf_counter() - started) * 1000

    matches: list[dict[str, Any]] = []
    ids = result.get("ids", [[]])[0]
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]
    for doc_id, document, metadata, distance in zip(ids, docs, metas, distances):
        matches.append(
            {
                "id": doc_id,
                "text": document,
                "title": metadata["title"],
                "domain": metadata["domain"],
                "category": metadata["category"],
                "source": metadata["source"],
                "distance": float(distance),
                "similarity": max(0.0, 1.0 - float(distance)),
            }
        )
    return matches, elapsed_ms


def evaluate_query(case: dict[str, Any], k: int = 5) -> dict[str, Any]:
    matches, elapsed_ms = retrieve(case["query"], case["domain"], top_k=k)
    retrieved_ids = [match["id"] for match in matches]
    relevant_ids = set(case["relevant_ids"])
    reciprocal_rank = next(
        (1.0 / rank for rank, doc_id in enumerate(retrieved_ids, start=1) if doc_id in relevant_ids),
        0.0,
    )
    return {
        "hit": bool(relevant_ids.intersection(retrieved_ids)),
        "reciprocal_rank": reciprocal_rank,
        "latency_ms": elapsed_ms,
        "retrieved_ids": retrieved_ids,
    }
