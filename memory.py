from __future__ import annotations

import time
import uuid
from typing import List, Dict, Optional

from chromadb import PersistentClient
from chromadb.utils import embedding_functions
from chromadb.api.types import (    Documents,
    Embeddings,
    Metadatas,
    IDs,
)

from ollama import Client as OllamaClient


class OllamaEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """A Chroma-compatible embedding function that calls Ollama locally."""

    def __init__(self, model: str = "nomic-embed-text:v1.5", host: str = "http://localhost:11434"):
        self.model = model
        self.client = OllamaClient(host=host)
    def __call__(self, texts: Documents) -> Embeddings:
        vectors: Embeddings = []
        for t in texts:
            # Ollama embeddings API
            resp = self.client.embeddings(model=self.model, prompt=t)
            vectors.append(resp["embedding"] if isinstance(resp, dict) else resp.get("embedding"))
        return vectors


class MemoryStore:
    """Long-term memory backed by ChromaDB + Ollama embeddings."""

    def __init__(
        self,
        persist_dir: str = ".memory_store",
        collection_name: str = "chat_long_term",
        embed_model: str = "nomic-embed-text:v1.5",
        host: str = "http://localhost:11434",
    ) -> None:
        self.client = PersistentClient(path=persist_dir)
        self.embedding_fn = OllamaEmbeddingFunction(model=embed_model, host=host)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, text: str, metadata: Optional[Dict] = None, id_: Optional[str] = None) -> str:
        doc_id = id_ or str(uuid.uuid4())
        self.collection.add(
            documents=[text],
            metadatas=[metadata or {}],
            ids=[doc_id],
        )
        return doc_id

    def recall(self, query: str, k: int = 5, where: Optional[Dict] = None) -> List[Dict]:
        res = self.collection.query(
            query_texts=[query],
            n_results=k,
            where=where,
        )
        out: List[Dict] = []
        # Flatten results
        for i in range(len(res.get("ids", [[]])[0])):
            out.append(
                {
                    "id": res["ids"][0][i],
                    "text": res["documents"][0][i],
                    "metadata": res["metadatas"][0][i],
                    "distance": res.get("distances", [[None]])[0][i],
                }
            )
        return out
