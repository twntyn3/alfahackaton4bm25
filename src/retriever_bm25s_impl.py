from __future__ import annotations
from pathlib import Path
import json
from typing import List, Dict, Any

from src.utils import logger
from rank_bm25 import BM25Okapi

class BM25sWrapper:
    """
    Лёгкий BM25-only retriever.
    Полностью автономный, не зависит от FlashRAG.

    Интерфейс:
    - retrieve(query, k)
    - retrieve_batch(queries, k, return_scores)
    """

    def __init__(
        self,
        bm25_corpus_path: str,
        k_retrieve: int = 180
    ):
        self.corpus_path = Path(bm25_corpus_path)
        self.k = int(k_retrieve)

        logger.info(f"Loading BM25 corpus from {self.corpus_path} ...")
        self.docs: List[Dict[str, Any]] = []
        self.texts: List[List[str]] = []

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                self.docs.append(doc)

                contents = doc.get("contents") or doc.get("text") or ""
                toks = contents.lower().split()
                self.texts.append(toks)

        logger.info("Building BM25 index...")
        self.bm25 = BM25Okapi(self.texts)
        logger.info(f"BM25 index ready. Loaded {len(self.docs)} chunks.")

    # -------------------------------------------------------------

    def retrieve(self, query: str, k=None):
        k = k or self.k
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)

        # сортируем id по score
        top = sorted(
            list(enumerate(scores)),
            key=lambda x: x[1],
            reverse=True
        )[:k]

        results = []
        for idx, score in top:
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

    # -------------------------------------------------------------

    def retrieve_batch(self, queries, k=None, return_scores=False):
        k = k or self.k

        all_results = []
        all_scores = []

        for q in queries:
            tokens = q.lower().split()
            scores = self.bm25.get_scores(tokens)

            top = sorted(
                list(enumerate(scores)),
                key=lambda x: x[1],
                reverse=True
            )[:k]

            result_list = []
            score_map = {}

            for idx, score in top:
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
            all_scores.append(score_map)

        return (all_results, all_scores) if return_scores else all_results