import json
import math
import numpy as np
from typing import List, Dict, Any, Optional
import httpx
from sqlalchemy.orm import Session
from studio.config import settings
from studio.database.models import VectorExemplar


def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    if not vec1 or not vec2 or len(vec1) != len(vec2):
        return 0.0
    v1 = np.array(vec1, dtype=np.float32)
    v2 = np.array(vec2, dtype=np.float32)
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))


class LocalVectorStore:
    """Manages exemplar vectors and fast cosine similarity search for few-shot prompt injection."""

    def __init__(self, ollama_url: str = settings.ollama_base_url):
        self.ollama_url = ollama_url

    def get_embedding(self, text: str) -> List[float]:
        """Fetch embedding from Ollama or fallback to deterministic hash projection."""
        try:
            with httpx.Client(timeout=4.0) as client:
                res = client.post(
                    f"{self.ollama_url}/api/embeddings",
                    json={"model": settings.ollama_model, "prompt": text}
                )
                if res.status_code == 200:
                    data = res.json()
                    if "embedding" in data:
                        return data["embedding"]
        except Exception:
            pass

        # Fallback: Deterministic high-dimensional hash projection (128-dim) for offline/mock test stability
        dim = 128
        vec = [0.0] * dim
        words = text.lower().split()
        for idx, word in enumerate(words):
            h = hash(word) % dim
            vec[h] += 1.0 / (idx + 1.0)
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def add_exemplar(
        self,
        db: Session,
        text: str,
        category: str = "hook",
        language: str = "en",
        performance_score: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> VectorExemplar:
        """Store an exemplar and its embedding in the database."""
        emb = self.get_embedding(text)
        exemplar = VectorExemplar(
            text=text,
            embedding_json=json.dumps(emb),
            category=category,
            language=language,
            performance_score=performance_score,
            metadata_json=json.dumps(metadata or {})
        )
        db.add(exemplar)
        db.commit()
        db.refresh(exemplar)
        return exemplar

    def search_similar(
        self,
        db: Session,
        query: str,
        category: Optional[str] = "hook",
        language: Optional[str] = None,
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        """Retrieve top-K most similar high-performing exemplars for prompt grounding."""
        query_emb = self.get_embedding(query)
        q = db.query(VectorExemplar)
        if category:
            q = q.filter(VectorExemplar.category == category)
        if language:
            q = q.filter(VectorExemplar.language == language)
            
        candidates = q.all()
        scored = []
        for cand in candidates:
            try:
                emb = json.loads(cand.embedding_json)
                sim = cosine_similarity(query_emb, emb)
                # Boost similarity by empirical performance score
                final_score = sim * (1.0 + (cand.performance_score - 1.0) * 0.3)
                scored.append((final_score, cand))
            except Exception:
                continue

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, item in scored[:top_k]:
            results.append({
                "id": item.id,
                "text": item.text,
                "score": score,
                "performance_score": item.performance_score,
                "language": item.language,
                "category": item.category,
                "metadata": json.loads(item.metadata_json) if item.metadata_json else {}
            })
        return results
