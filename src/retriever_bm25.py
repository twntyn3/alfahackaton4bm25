from __future__ import annotations
from pathlib import Path
import json
from typing import List, Dict, Any, Optional

from src.utils import logger
from src.table_processor import enhance_query_for_numerics
from src.text_processor import normalize_for_retrieval
from src.query_validator import clean_query, is_valid_query

from bm25s import BM25  # твой собственный bm25s


class PureBM25Retriever:
    """
    Лёгкий BM25-only retriever без FlashRAG.
    Работает напрямую по chunks.jsonl / corpus.jsonl.
    """

    def __init__(
        self,
        bm25_corpus_path: str,
        k_retrieve: int = 180,
        enhance_numerics: bool = True,
        normalization_mode: str = "smart",
    ):
        self.corpus_path = Path(bm25_corpus_path)
        self.k = int(k_retrieve)
        self.enhance_numerics = enhance_numerics
        self.normalization_mode = normalization_mode

        logger.info(f"Loading BM25 corpus from {self.corpus_path} ...")
        self.docs: List[Dict[str, Any]] = []
        self.texts: List[str] = []

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                self.docs.append(doc)

                contents = doc.get("contents") or doc.get("text") or ""
                self.texts.append(contents if contents else "")

        logger.info("Building BM25 index (bm25s)...")
        self.bm25 = BM25(self.texts)
        logger.info(f"BM25 index ready. Loaded {len(self.docs)} chunks.")

    # ---------------------------------------------------------------------- #
    # Query preparation
    # ---------------------------------------------------------------------- #

    def _prepare_query(self, query: str) -> str:
        if not query or not query.strip():
            return "запрос"

        cleaned = clean_query(query)
        if cleaned is None or not is_valid_query(cleaned):
            return "запрос"

        try:
            normalized = normalize_for_retrieval(cleaned, mode=self.normalization_mode)
        except Exception:
            normalized = cleaned

        if not normalized.strip():
            return "запрос"

        if self.enhance_numerics:
            normalized = enhance_query_for_numerics(normalized)

        return normalized.strip()

    # ---------------------------------------------------------------------- #
    # Retrieval
    # ---------------------------------------------------------------------- #

    def _run_bm25(self, query: str, k: int):
        if hasattr(self.bm25, "search"):
            return self.bm25.search(query, top_k=k)
        if hasattr(self.bm25, "get_top_k"):
            return self.bm25.get_top_k(query, k)
        if hasattr(self.bm25, "run"):
            return self.bm25.run(query, k)
        if hasattr(self.bm25, "get_scores"):
            import numpy as np
            scores = self.bm25.get_scores(query)
            idx = np.argsort(scores)[::-1][:k]
            return [(int(i), float(scores[i])) for i in idx]

        raise RuntimeError("bm25s has no known retrieval method")
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return top-k BM25 candidates."""
        k = k or self.k
        q = self._prepare_query(query)

        hits = self._run_bm25(q, k)
        results: List[Dict[str, Any]] = []

        for idx, score in hits:
            doc = self.docs[idx]
            results.append({
                "chunk_id": doc.get("chunk_id", idx),
                "doc_id": doc.get("doc_id"),
                "score": float(score),
                "bm25_score": float(score),
                "dense_score": 0.0,
                "title": doc.get("title") or doc.get("metadata", {}).get("title", ""),
                "text": doc.get("text") or doc.get("contents", ""),
                "metadata": doc.get("metadata", {}),
            })

        return results

    def retrieve_batch(
        self,
        queries: List[str],
        k: Optional[int] = None,
        return_scores: bool = False,
    ):
        k = k or self.k

        prepared = [self._prepare_query(q) for q in queries]
        all_results: List[List[Dict[str, Any]]] = []
        scores_out: List[Dict[str, float]] = []

        for q in prepared:
            hits = self._run_bm25(q, k)

            result_list = []
            score_map = {}

            for idx, score in hits:
                doc = self.docs[idx]
                c = {
                    "chunk_id": doc.get("chunk_id", idx),
                    "doc_id": doc.get("doc_id"),
                    "score": float(score),
                    "bm25_score": float(score),
                    "dense_score": 0.0,
                    "title": doc.get("title") or doc.get("metadata", {}).get("title", ""),
                    "text": doc.get("text") or doc.get("contents", ""),
                    "metadata": doc.get("metadata", {}),
                }
                result_list.append(c)
                score_map[str(c["chunk_id"])] = float(score)

            all_results.append(result_list)
            scores_out.append(score_map)

        return (all_results, scores_out) if return_scores else all_results