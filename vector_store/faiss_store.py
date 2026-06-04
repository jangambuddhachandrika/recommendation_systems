"""
FAISS-based vector store for semantic item search.
Stores dense item embeddings and supports approximate nearest-neighbor search.
"""
import numpy as np
import os
import json
import pickle
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """
    Dense vector index using FAISS for fast approximate nearest-neighbor search.
    Supports semantic search and item similarity lookups.
    """

    def __init__(self, dim: int = 128, index_type: str = "IVFFlat"):
        self.dim = dim
        self.index_type = index_type
        self.index = None
        self.item_ids: List[str] = []
        self.item_metadata: Dict[str, Dict] = {}
        self.is_built = False

    def _create_index(self, n_vectors: int):
        try:
            import faiss
        except ImportError:
            raise RuntimeError("faiss-cpu not installed. Run: pip install faiss-cpu")

        if self.index_type == "Flat" or n_vectors < 1000:
            index = faiss.IndexFlatIP(self.dim)
        else:
            nlist = min(int(np.sqrt(n_vectors)), 256)
            quantizer = faiss.IndexFlatIP(self.dim)
            index = faiss.IndexIVFFlat(quantizer, self.dim, nlist, faiss.METRIC_INNER_PRODUCT)
        return index

    def build(self, item_embeddings: List[Tuple[str, np.ndarray, Dict]]) -> None:
        """
        Build the FAISS index.

        item_embeddings: [(item_id, embedding_vector, metadata_dict), ...]
        embedding_vector: numpy array of shape (dim,), L2-normalized for cosine similarity
        """
        try:
            import faiss
        except ImportError:
            logger.warning("faiss-cpu not installed, semantic search disabled")
            return

        if not item_embeddings:
            logger.warning("No embeddings to index")
            return

        self.item_ids = [ie[0] for ie in item_embeddings]
        self.item_metadata = {ie[0]: ie[2] for ie in item_embeddings}

        embeddings = np.array([ie[1] for ie in item_embeddings], dtype=np.float32)
        faiss.normalize_L2(embeddings)

        self.index = self._create_index(len(item_embeddings))
        if hasattr(self.index, "train"):
            self.index.train(embeddings)
        self.index.add(embeddings)

        self.is_built = True
        logger.info(f"FAISS index built: {len(self.item_ids)} items, dim={self.dim}")

    def add_item(self, item_id: str, embedding: np.ndarray, metadata: Dict = None) -> None:
        """Add a single item to an existing index."""
        try:
            import faiss
        except ImportError:
            return

        if not self.is_built:
            self.build([(item_id, embedding, metadata or {})])
            return

        vec = embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(vec)
        self.item_ids.append(item_id)
        self.item_metadata[item_id] = metadata or {}
        self.index.add(vec)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        exclude_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Search for items similar to the query embedding.
        Returns (item_id, cosine_similarity_score) pairs.
        """
        try:
            import faiss
        except ImportError:
            return []

        if not self.is_built or self.index is None:
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)

        fetch_k = min(top_k * 3, len(self.item_ids))
        distances, indices = self.index.search(query, fetch_k)

        exclude_set = set(exclude_ids or [])
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.item_ids):
                continue
            item_id = self.item_ids[idx]
            if item_id not in exclude_set:
                results.append((item_id, float(dist)))
            if len(results) >= top_k:
                break

        return results

    def similar_to_item(self, item_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Find items similar to a given item by its embedding."""
        try:
            import faiss
        except ImportError:
            return []

        if not self.is_built:
            return []

        idx = None
        for i, iid in enumerate(self.item_ids):
            if iid == item_id:
                idx = i
                break

        if idx is None:
            return []

        vec = np.zeros((1, self.dim), dtype=np.float32)
        self.index.reconstruct(idx, vec[0])
        return self.search(vec[0], top_k=top_k + 1, exclude_ids=[item_id])

    def save(self, path: str) -> None:
        try:
            import faiss
        except ImportError:
            return

        os.makedirs(path, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(path, "faiss.index"))
        meta = {
            "dim": self.dim,
            "index_type": self.index_type,
            "item_ids": self.item_ids,
            "item_metadata": self.item_metadata,
            "is_built": self.is_built,
        }
        with open(os.path.join(path, "faiss_meta.json"), "w") as f:
            json.dump(meta, f)
        logger.info(f"FAISS index saved to {path}")

    @classmethod
    def load(cls, path: str) -> "FAISSVectorStore":
        try:
            import faiss
        except ImportError:
            logger.warning("faiss-cpu not installed")
            return cls()

        meta_path = os.path.join(path, "faiss_meta.json")
        index_path = os.path.join(path, "faiss.index")

        if not os.path.exists(meta_path):
            logger.warning(f"No FAISS metadata at {path}")
            return cls()

        with open(meta_path) as f:
            meta = json.load(f)

        store = cls(dim=meta["dim"], index_type=meta["index_type"])
        store.item_ids = meta["item_ids"]
        store.item_metadata = meta["item_metadata"]
        store.is_built = meta["is_built"]

        if os.path.exists(index_path):
            store.index = faiss.read_index(index_path)

        logger.info(f"FAISS index loaded from {path}")
        return store
