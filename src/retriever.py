"""FlashRAG-backed hybrid retriever."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FLASHRAG_PATH = PROJECT_ROOT / "FlashRAG"
if str(FLASHRAG_PATH) not in sys.path:
    sys.path.insert(0, str(FLASHRAG_PATH))

from flashrag.retriever.retriever import MultiRetrieverRouter  # type: ignore

from src.table_processor import enhance_query_for_numerics
from src.utils import logger, resolve_device


class HybridRetriever:
    """Wrapper around FlashRAG's `MultiRetrieverRouter` tuned for bm25s + dense fusion."""

    def __init__(
        self,
        faiss_index_path: str,
        faiss_meta_path: Optional[str],  # kept for backwards compatibility; unused
        bm25_index_dir: str,
        bm25_corpus_path: str,
        embedding_model_name: str,
        device: str = "cuda",
        normalize_embeddings: bool = True,  # kept for API compatibility
        query_batch_size: int = 32,
        weight_dense: float = 0.6,
        weight_bm25: float = 0.4,
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        enhance_numerics: bool = True,
        normalization_mode: str = "smart",  # normalization mode for queries
        min_score_threshold: float = 0.0,  # minimum score threshold before reranking
        filter_by_document_type: bool = False,  # filter candidates by document type
        prefer_table_chunks: bool = False,  # prefer chunks with tables for numeric queries
        embedding_fp16: bool = True,
        faiss_use_gpu: bool = True,
        faiss_gpu_device: Optional[int] = None,  # kept for API compatibility
        faiss_use_fp16: bool = True,
    ) -> None:
        # неиспользуемые параметры, оставлены для совместимости
        del faiss_meta_path
        del normalize_embeddings
        del faiss_gpu_device

        self.device = resolve_device(device)
        self.embedding_model_name = embedding_model_name
        self.query_batch_size = max(1, int(query_batch_size))
        self.fusion_method = fusion_method
        self.rrf_k = int(rrf_k)
        self.weight_dense = float(weight_dense)
        self.weight_bm25 = float(weight_bm25)
        self.enhance_numerics = enhance_numerics
        self.normalization_mode = normalization_mode
        self.min_score_threshold = float(min_score_threshold)
        self.filter_by_document_type = bool(filter_by_document_type)
        self.prefer_table_chunks = bool(prefer_table_chunks)
        self.embedding_fp16 = bool(embedding_fp16)
        self.faiss_use_gpu = bool(faiss_use_gpu)
        self.faiss_use_fp16 = bool(faiss_use_fp16)
        self.default_topk = 200  # Increased to support k_retrieve=180

        # пути для BM25
        self.bm25_index_dir = Path(bm25_index_dir)
        self.bm25_corpus_path = Path(bm25_corpus_path)

        # FAISS index is optional: если его нет — работаем в BM25-only режиме.
        if faiss_index_path:
            p = Path(faiss_index_path)
            if p.exists():
                self.faiss_index_path = p
            else:
                logger.warning(
                    "FAISS index not found at %s. Running HybridRetriever in BM25-only mode.",
                    p,
                )
                self.faiss_index_path = None
        else:
            self.faiss_index_path = None

        # pooling_method только если FAISS есть
        self.faiss_pooling_method = "mean"
        if self.faiss_index_path is not None:
            faiss_meta_path = self.faiss_index_path.parent / "faiss_meta.json"
            if faiss_meta_path.exists():
                try:
                    import json

                    with open(faiss_meta_path, "r", encoding="utf-8") as f:
                        faiss_meta = json.load(f)
                    self.faiss_pooling_method = faiss_meta.get("pooling_method", "mean")
                except Exception as e:
                    logger.warning(
                        "Could not load FAISS metadata: %s, using default pooling_method='mean'",
                        e,
                    )
            else:
                logger.warning(
                    "FAISS metadata not found at %s, using default pooling_method='mean'",
                    faiss_meta_path,
                )
        else:
            logger.info("FAISS index is not available. Using BM25-only retrieval.")

        # ❗ ВАЖНО: router создаём всегда, даже в BM25-only режиме
        router_config = self._build_router_config()
        self.router = MultiRetrieverRouter(router_config)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def retrieve(
        self,
        query: str,
        k: int = 50,
        return_scores: bool = False,
        fusion_method: Optional[str] = None,
    ):
        results, scores = self.retrieve_batch(
            [query], k=k, return_scores=True, fusion_method=fusion_method
        )
        if return_scores:
            return (results[0] if results else [], scores[0] if scores else {})
        return results[0] if results else []

    def retrieve_batch(
        self,
        queries: List[str],
        k: int = 50,
        return_scores: bool = False,
        fusion_method: Optional[str] = None,
    ):
        if not queries:
            return ([], []) if return_scores else []

        topk = max(1, int(k))
        method = fusion_method or self.fusion_method
        prepared_queries = self._prepare_queries(queries)

        self.router.final_topk = topk
        self.router.merge_method = method
        self._update_retriever_topk(topk)

        if method == "weighted":
            self.router.weights = self._normalized_weights()

        results, score_lists = self.router.batch_search(
            prepared_queries, num=topk, return_score=True
        )

        processed_results: List[List[Dict[str, Any]]] = []
        processed_scores: List[Dict[str, Dict[str, float]]] = []

        for idx, docs in enumerate(results):
            raw_scores: List[float] = []
            # score_lists после RRF — это уже финальный гибридный скор
            if idx < len(score_lists):
                candidate_scores = score_lists[idx]
                if isinstance(candidate_scores, list):
                    raw_scores = candidate_scores

            candidates: List[Dict[str, Any]] = []
            original_query = queries[idx] if idx < len(queries) else ""
            is_numeric_query = self._is_numeric_query(original_query)

            # DEBUG: показать структуру doc и наличие source_scores
            if docs:
                sample_doc = docs[0]
                has_bm25 = "bm25_score" in sample_doc
                has_dense = "dense_score" in sample_doc
                has_source_scores = "source_scores" in sample_doc
                logger.debug(
                    "Query %s: Sample doc has bm25_score=%s, dense_score=%s, "
                    "source_scores=%s",
                    idx,
                    has_bm25,
                    has_dense,
                    has_source_scores,
                )
                logger.debug("  Sample doc keys: %s", list(sample_doc.keys()))
                score_like = {
                    k: sample_doc[k]
                    for k in sample_doc.keys()
                    if "score" in k.lower() or "bm25" in k.lower() or "dense" in k.lower()
                }
                logger.debug("  Sample doc score-like fields: %s", score_like)
                if has_source_scores:
                    logger.debug("  Sample source_scores: %s", sample_doc.get("source_scores"))

            for doc_idx, doc in enumerate(docs[:topk]):
                fallback_score = raw_scores[doc_idx] if doc_idx < len(raw_scores) else None
                candidate = self._to_candidate(
                    doc,
                    fallback_score=fallback_score,
                    query=original_query,
                )

                # фильтр по минимальному скору
                if self.min_score_threshold > 0.0 and candidate["score"] < self.min_score_threshold:
                    continue

                # фильтры/приоритеты по типу документа
                if self.filter_by_document_type or self.prefer_table_chunks:
                    has_table = candidate.get("has_table", False) or self._detect_table_in_candidate(
                        candidate
                    )
                    candidate["has_table"] = has_table

                    # бустим таблицы для числовых запросов
                    if self.prefer_table_chunks and is_numeric_query and has_table:
                        candidate["score"] = candidate["score"] * 1.2

                candidates.append(candidate)

            processed_results.append(candidates)
            if return_scores:
                processed_scores.append(
                    {
                        "hybrid": {cand["chunk_id"]: cand["score"] for cand in candidates},
                        "dense": {cand["chunk_id"]: cand["dense_score"] for cand in candidates},
                        "bm25": {cand["chunk_id"]: cand["bm25_score"] for cand in candidates},
                    }
                )

        if return_scores:
            return processed_results, processed_scores
        return processed_results

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _prepare_queries(self, queries: List[str]) -> List[str]:
        from src.text_processor import normalize_for_retrieval
        from src.query_validator import clean_query, is_valid_query

        prepared: List[str] = []
        for query in queries:
            # 1) Совсем пустой запрос
            if not query or not query.strip():
                # раньше был пробел → ломал BM25, сейчас осмысленный токен
                prepared.append("запрос")
                continue

            original_query = query.strip()

            # 2) Чистка текста
            cleaned_query = clean_query(original_query)
            if cleaned_query is None or not is_valid_query(cleaned_query):
                prepared.append("запрос")
                continue

            # 3) Нормализация под BM25 / dense
            try:
                normalized = normalize_for_retrieval(
                    cleaned_query,
                    mode=self.normalization_mode,
                )
            except Exception:
                normalized = cleaned_query

            # 4) Проверяем, что после нормализации что-то осталось
            if not normalized or not normalized.strip():
                if cleaned_query and cleaned_query.strip():
                    prepared.append(cleaned_query.strip())
                else:
                    prepared.append("запрос")
            else:
                prepared.append(normalized.strip())

        return prepared

    def _normalized_weights(self) -> Dict[str, float]:
        raw = {
            "dense": max(0.0, self.weight_dense),
            "bm25": max(0.0, self.weight_bm25),
        }
        total = sum(raw.values())
        if total <= 0:
            return {name: 0.5 for name in raw}
        return {name: value / total for name, value in raw.items()}

    def _update_retriever_topk(self, topk: int) -> None:
        for retriever in self.router.retriever_list:
            retriever.topk = topk
            if hasattr(retriever, "batch_size"):
                retriever.batch_size = self.query_batch_size

    def _build_router_config(self) -> Dict[str, Any]:
        """
        BM25-only конфиг для MultiRetrieverRouter.
        Никаких dense-ретриверов, только bm25s.
        """
        merge_method = (
            self.fusion_method if self.fusion_method in {"weighted", "rrf"} else "rrf"
        )

        # --- BM25 retriever config ---
        bm25_config: Dict[str, Any] = {
            "name": "bm25",
            "retrieval_method": "bm25s",
            "retrieval_model_path": str(self.bm25_index_dir),
            "retrieval_topk": self.default_topk,
            "retrieval_batch_size": self.query_batch_size,
            "retrieval_query_max_length": 256,
            "instruction": None,
            "index_path": str(self.bm25_index_dir),
            "corpus_path": str(self.bm25_corpus_path),
            "enhance_numerics": self.enhance_numerics,
            "normalization_mode": self.normalization_mode,
            "min_score_threshold": self.min_score_threshold,
            "filter_by_document_type": self.filter_by_document_type,
            "prefer_table_chunks": self.prefer_table_chunks,
            "silent_retrieval": True,
        }

        # сейчас — чистый BM25
        retriever_list = [bm25_config]

        multi_retriever_setting: Dict[str, Any] = {
            "merge_method": merge_method,
            "topk": self.default_topk,
            "retriever_list": retriever_list,
        }

        return {
            "device": self.device,
            "silent_retrieval": True,
            "multi_retriever_setting": multi_retriever_setting,
        }

    def _resolve_bm25_index_path(self) -> Path:
        candidate = self.bm25_index_dir / "bm25"
        if candidate.exists():
            return candidate
        return self.bm25_index_dir

    def _compute_title_text_scores(self, doc: Dict[str, Any], query: str) -> tuple[float, float]:
        """
        Compute separate scores for title and text portions of the document.
        Returns:
            (title_score, text_score)
        """
        title = doc.get("title", "").strip()
        text = doc.get("text", "").strip()
        contents = doc.get("contents", "").strip()

        # If contents is in format "title\ntext", split it
        if not title and contents:
            parts = contents.split("\n", 1)
            if len(parts) == 2:
                title = parts[0].strip()
                text = parts[1].strip()
            else:
                text = contents

        source_scores = doc.get("source_scores", {}) or {}

        def _safe_float(v: Any, default: float = 0.0) -> float:
            try:
                if v is None:
                    return default
                x = float(v)
                if x != x:  # NaN
                    return default
                return x
            except (TypeError, ValueError):
                return default

        normalized_ss = {str(k).lower(): v for k, v in source_scores.items()}

        # dense
        dense_raw = doc.get("dense_score", None)
        if dense_raw is None:
            for key in ("dense", "embedding", "dense_embedding"):
                if key in normalized_ss and normalized_ss[key] is not None:
                    dense_raw = normalized_ss[key]
                    break

        # bm25
        bm25_raw = doc.get("bm25_score", None)
        if bm25_raw is None:
            for key in ("bm25s", "bm25", "sparse", "bm25_sparse"):
                if key in normalized_ss and normalized_ss[key] is not None:
                    bm25_raw = normalized_ss[key]
                    break

        dense_score = _safe_float(dense_raw, 0.0)
        bm25_score = _safe_float(bm25_raw, 0.0)
        base_score = max(dense_score, bm25_score) if (dense_score > 0 or bm25_score > 0) else 0.0

        if not query or base_score == 0.0:
            return (0.0, 0.0)

        query_lower = query.lower()
        query_terms = set(query_lower.split())

        title_lower = title.lower() if title else ""
        text_lower = text.lower() if text else ""

        title_matches = sum(1 for term in query_terms if term in title_lower) if title_lower else 0
        text_matches = sum(1 for term in query_terms if term in text_lower) if text_lower else 0

        total_terms = len(query_terms)
        if total_terms == 0:
            return (base_score * 0.5, base_score * 0.5)

        title_ratio = title_matches / total_terms
        text_ratio = text_matches / total_terms

        total_ratio = title_ratio + text_ratio
        if total_ratio == 0:
            title_ratio = 0.5
            text_ratio = 0.5
        else:
            title_ratio = title_ratio / total_ratio
            text_ratio = text_ratio / total_ratio

        title_score = base_score * title_ratio
        text_score = base_score * text_ratio

        return (title_score, text_score)

    def _to_candidate(
        self,
        doc: Dict[str, Any],
        fallback_score: Optional[float] = None,
        query: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Преобразует doc из FlashRAG в единый кандидат.
        Аккуратно достаёт bm25_score и dense_score из разных мест.
        """
        source_scores = doc.get("source_scores") or {}

        def _to_float(v: Any, default: Optional[float] = None) -> Optional[float]:
            try:
                if v is None:
                    return default
                x = float(v)
                if x != x:  # NaN
                    return default
                return x
            except (TypeError, ValueError):
                return default

        normalized_ss = {str(k).lower(): v for k, v in source_scores.items()}

        # общий финальный скор
        score_raw = doc.get("score", fallback_score if fallback_score is not None else 0.0)

        # --- dense_score ---
        dense_raw = doc.get("dense_score", None)
        if dense_raw is None:
            for key in ("dense", "embedding", "dense_embedding"):
                if key in normalized_ss and normalized_ss[key] is not None:
                    dense_raw = normalized_ss[key]
                    break

        # --- bm25_score ---
        bm25_raw = doc.get("bm25_score", None)
        if bm25_raw is None:
            # пробуем по разным ключам в source_scores
            for key in ("bm25s", "bm25", "sparse", "bm25_sparse"):
                if key in normalized_ss and normalized_ss[key] is not None:
                    bm25_raw = normalized_ss[key]
                    break

        # BM25-only fallback: когда нет FAISS, doc["score"] = BM25
        if bm25_raw is None and self.faiss_index_path is None:
            bm25_raw = score_raw

        score = _to_float(score_raw, 0.0) or 0.0
        dense_score = _to_float(dense_raw, None)
        bm25_score = _to_float(bm25_raw, None)

        # doc_id / chunk_id
        chunk_id = doc.get("chunk_id") or doc.get("id") or ""
        doc_id = doc.get("doc_id", None)
        try:
            if doc_id is None and "web_id" in doc:
                doc_id = int(doc["web_id"])
        except (TypeError, ValueError):
            doc_id = None

        metadata = doc.get("metadata") or {}
        title = doc.get("title") or metadata.get("title") or ""
        chunk_type = metadata.get("chunk_type", "text")
        section = metadata.get("section")

        candidate: Dict[str, Any] = {
            "chunk_id": str(chunk_id),
            "doc_id": str(doc_id) if doc_id is not None else None,
            "score": score,
            "dense_score": dense_score if dense_score is not None else 0.0,
            "bm25_score": bm25_score if bm25_score is not None else 0.0,
            "title": title,
            "section": section,
            "chunk_type": chunk_type,
            "metadata": metadata,
        }

        return candidate

    @staticmethod
    def _is_numeric_query(query: str) -> bool:
        """Check if query contains numeric patterns (numbers, rates, amounts, etc.)."""
        import re

        if re.search(r"\d+", query):
            return True
        numeric_terms = [
            "процент",
            "ставка",
            "сумма",
            "лимит",
            "комиссия",
            "курс",
            "цена",
            "стоимость",
        ]
        q = query.lower()
        return any(term in q for term in numeric_terms)

    @staticmethod
    def _detect_table_in_candidate(candidate: Dict[str, Any]) -> bool:
        """Detect if candidate contains table structure."""
        from src.table_processor import detect_table

        contents = candidate.get("contents") or candidate.get("text") or ""
        return detect_table(contents)