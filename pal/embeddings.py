import os
import json
from typing import List

from sentence_transformers import SentenceTransformer


class TextEmbeddingService:
    """Encodes question texts once and caches to disk for reuse."""

    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2', cache_path: str = 'data/emb_cache_minilm.json') -> None:
        self.model = SentenceTransformer(model_name)
        self.cache_path = cache_path
        self._cache = self._load_cache()

    def _load_cache(self) -> dict:
        if os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, 'r') as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        with open(self.cache_path, 'w') as f:
            json.dump(self._cache, f)

    def encode_texts(self, ids: List[str], texts: List[str]) -> List[List[float]]:
        assert len(ids) == len(texts)
        to_compute_idx = [i for i, qid in enumerate(ids) if qid not in self._cache]
        if to_compute_idx:
            to_compute_texts = [texts[i] for i in to_compute_idx]
            embeddings = self.model.encode(to_compute_texts, show_progress_bar=False, convert_to_numpy=True).tolist()
            for j, idx in enumerate(to_compute_idx):
                self._cache[ids[idx]] = embeddings[j]
            self._save_cache()
        return [self._cache[qid] for qid in ids]
