#!/usr/bin/env python3
"""
Evaluate retrieval pipeline: hybrid retrieval + reranking + metrics.

Usage:
    python scripts/eval.py --config configs/base.yaml
"""
import argparse
import copy
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import torch
except Exception:  # pragma: no cover - torch is required in runtime env
    torch = None  # type: ignore

# Increase CSV field size limit to handle large text fields
import csv
csv.field_size_limit(min(2**31 - 1, 10 * 1024 * 1024))

# add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "FlashRAG"))

import yaml
from src.batch_processor import optimize_batch_size
from src.evaluator import RetrievalEvaluator
from src.failure_logger import FailureLogger
from src.query_validator import validate_and_clean_questions
from src.reranker import Reranker
from src.reranker_ensemble import RerankerEnsemble
from src.retriever import HybridRetriever
from src.utils import get_timestamp, logger, resolve_device
from src.retriever_bm25s_impl import BM25sWrapper

def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_questions(csv_path: str) -> list[tuple[int, str]]:
    """Read questions from CSV file."""
    import csv
    questions = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q_id = int(row.get("q_id", 0))
            query = row.get("query", "").strip()
            if q_id and query:
                questions.append((q_id, query))
    return questions


def _is_cuda_oom(exc: Exception) -> bool:
    """Detect CUDA OOM exceptions."""
    message = str(exc).lower()
    return "cuda out of memory" in message or "cublas_status_alloc_failed" in message


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval pipeline")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to config file")
    parser.add_argument("--ground_truth", help="Path to ground truth JSON file (optional)")
    parser.add_argument(
        "--mode",
        choices=["retriever", "retriever+reranker", "auto"],
        default="auto",
        help="Evaluation mode: 'retriever' (no reranker), 'retriever+reranker' (with reranker), 'auto' (use config)"
    )
    args = parser.parse_args()
    
    # load configs
    config = load_config(args.config)
    models_config = load_config(project_root / "configs" / "models.yaml")
    
    # get paths
    questions_path = config["data"]["raw_questions"]
    bm25_dir = config["indexes"]["bm25_dir"]
    reports_dir = config["outputs"]["reports_dir"]
    logs_dir = config["outputs"]["logs_dir"]
    
    # get parameters
    retrieval_config = config["retrieval"]
    k_retrieve = retrieval_config["k_retrieve"]
    k_final = retrieval_config["k_final"]
    k_rerank = retrieval_config.get("k_rerank", min(k_retrieve, 20))
    
    # Determine reranker usage based on mode
    if args.mode == "retriever":
        use_reranker = False
        logger.info("Mode: retriever only (reranker disabled)")
    elif args.mode == "retriever+reranker":
        use_reranker = True
        logger.info("Mode: retriever + reranker")
    else:  # auto
        use_reranker = retrieval_config.get("use_reranker", True)
        logger.info(f"Mode: auto (use_reranker={use_reranker} from config)")
    
    reranker_config = models_config["reranker"]
    faiss_config = models_config.get("faiss", {})
    bm25_corpus_override = retrieval_config.get("bm25_corpus_path")
    
    # read questions
    logger.info(f"Reading questions from {questions_path}")
    questions = read_questions(questions_path)
    logger.info(f"Loaded {len(questions)} questions")
    
    # validate and clean questions
    logger.info("Validating and cleaning questions...")
    questions, validation_stats = validate_and_clean_questions(questions)
    logger.info(
        f"Questions validation: total={validation_stats['total']}, "
        f"valid={validation_stats['valid']}, cleaned={validation_stats['cleaned']}, "
        f"removed={validation_stats['removed']}"
    )
    

    if validation_stats['removed'] > 0:
        logger.warning(f"Removed {validation_stats['removed']} invalid questions")
    
        # 🔧 DEBUG: ограничиваем кол-во вопросов для быстрого теста
    MAX_QUESTIONS = 3
    questions = questions[:MAX_QUESTIONS]
    logger.info(f"DEBUG: limiting to first {len(questions)} questions for fast test")

    # initialize retriever
    logger.info("Initializing BM25-only retriever (FAISS disabled for local debug)...")

    # В BM25-only режиме FAISS индекс нам вообще не нужен
    faiss_index_path = None
    faiss_meta_path = None

    bm25_corpus_path = bm25_corpus_override or str(Path(bm25_dir) / "chunks.jsonl")
    embeddings_config = models_config["embeddings"]
    embedding_device = resolve_device(embeddings_config.get("device", "auto"))
    # Get normalization mode from config
    text_processing = config.get("text_processing", {})
    normalization_mode = text_processing.get("normalization_mode", "smart")
    
    from src.retriever_bm25 import PureBM25Retriever

    retriever =  BM25sWrapper(
        bm25_corpus_path="data/processed/chunks.jsonl",
        k_retrieve=180,
    )
    num_workers = max(1, retrieval_config.get("num_workers", 4))

    faiss_gpu_active = getattr(retriever, "faiss_use_gpu", False)

    if faiss_gpu_active and num_workers > 1:
        logger.warning(
            "FAISS GPU search does not support concurrent threads on this GPU. "
            "Forcing num_workers=1 to avoid StackDeviceMemory errors."
        )
        num_workers = 1

    # initialize reranker if enabled (single or ensemble)
    reranker = None
    reranker_lock = threading.Lock()
    reranker_oom_retries = max(0, int(retrieval_config.get("reranker_oom_retries", 1)))
    if use_reranker:
        reranker_device = resolve_device(reranker_config.get("device", "auto"))
        ensemble_config = models_config.get("reranker_ensemble", {})
        
        if ensemble_config.get("enabled", False):
            logger.info("Initializing ensemble reranker...")
            reranker = RerankerEnsemble(
                model_names=ensemble_config.get("models", [reranker_config["model_name"]]),
                weights=ensemble_config.get("weights"),
                device=reranker_device,
                batch_size=retrieval_config.get("reranker_batch_size", reranker_config.get("batch_size", 64)),
                max_length=reranker_config.get("max_length", 512),
                use_fp16=reranker_config.get("use_fp16", False),
                second_pass=ensemble_config.get("second_pass", False),
                second_pass_topk=ensemble_config.get("second_pass_topk", 20),
            )
        else:
            logger.info("Initializing single reranker...")
            reranker = Reranker(
                model_name=reranker_config["model_name"],
                device=reranker_device,
                batch_size=retrieval_config.get("reranker_batch_size", reranker_config.get("batch_size", 64)),
                max_length=reranker_config.get("max_length", 512),
                use_fp16=reranker_config.get("use_fp16", False),
            )
    
    # initialize evaluator
    evaluator = RetrievalEvaluator()
    # Load ground truth from command line arg or config
    ground_truth_path = args.ground_truth or config.get("evaluation", {}).get("ground_truth_path")
    if ground_truth_path:
        ground_truth_path = Path(ground_truth_path)
        if ground_truth_path.exists():
            evaluator.load_ground_truth(str(ground_truth_path))
            logger.info(f"Loaded ground truth for {len(evaluator.ground_truth)} queries")
        else:
            logger.warning(f"Ground truth file not found: {ground_truth_path}")
    
    # Check consistency between questions and ground truth
    question_q_ids = set(q_id for q_id, _ in questions)
    if evaluator.ground_truth:
        gt_q_ids = set(evaluator.ground_truth.keys())
        missing_in_gt = question_q_ids - gt_q_ids
        missing_in_questions = gt_q_ids - question_q_ids
        
        if missing_in_gt:
            logger.warning(
                f"Found {len(missing_in_gt)} questions without ground truth "
                f"(examples: {sorted(list(missing_in_gt))[:5]})"
            )
        if missing_in_questions:
            logger.warning(
                f"Found {len(missing_in_questions)} ground truth entries without questions "
                f"(examples: {sorted(list(missing_in_questions))[:5]})"
            )
        
        common = question_q_ids & gt_q_ids
        logger.info(
            f"Ground truth coverage: {len(common)}/{len(question_q_ids)} questions "
            f"({len(common)*100/len(question_q_ids):.1f}%)"
        )
    else:
        logger.warning("No ground truth loaded - evaluation metrics will be limited")
    
    # initialize failure logger
    failure_logger = FailureLogger(evaluator.ground_truth)
    
    # process questions
    total_questions = len(questions)
    logger.info(f"Processing {total_questions} questions...")
    sys.stdout.flush()
    results: dict[int, list[int]] = {}
    candidate_logs = []
    
    start_time = time.time()
    last_log_time = start_time
    processed = 0
    first_question_logged = False
    diagnostic_recall_computed = False  # Track if diagnostic recall@50 was computed
    
    base_batch_size = max(1, retrieval_config.get("batch_size", 64))
    min_retrieval_batch = max(
        1,
        retrieval_config.get("min_retrieval_batch_size", min(16, base_batch_size)),
    )
    max_retrieval_batch = max(
        min_retrieval_batch,
        retrieval_config.get("max_retrieval_batch_size", base_batch_size),
    )
    retrieval_batch_size = optimize_batch_size(
        base_batch_size,
        total_questions,
        min_batch=min_retrieval_batch,
        max_batch=max_retrieval_batch,
    )
    logger.info(
        "Optimized batch size: %s (min=%s, max=%s), workers: %s",
        retrieval_batch_size,
        min_retrieval_batch,
        max_retrieval_batch,
        num_workers,
    )
    
    # progress bar configured not to interfere with logging
    progress_bar = None
    try:
        from tqdm import tqdm
        progress_bar = tqdm(total=total_questions, desc="Processing", unit="q", file=sys.stderr, mininterval=5.0)
    except ImportError:
        logger.warning("tqdm not available, progress bar disabled")
    
    logger.info("Starting multi-threaded question processing loop...")
    sys.stdout.flush()
    
    def process_batch(batch_data: Tuple[int, List[Tuple[int, str]]]) -> Tuple[Dict[int, List[int]], List[Dict], int]:
        """Process a single batch and return results, logs, and count."""
        nonlocal diagnostic_recall_computed
        batch_start, batch = batch_data
        q_ids = [q for q, _ in batch]
        query_texts = [query for _, query in batch]
        batch_results: Dict[int, List[int]] = {}
        batch_logs: List[Dict] = []
        
        batch_candidates = [[] for _ in batch]
        batch_scores = [{} for _ in batch]
        
        try:
            batch_candidates, batch_scores = retriever.retrieve_batch(
                query_texts,
                k=k_retrieve,
                return_scores=True,
            )
        except Exception as e:
            logger.error(f"Batch retrieval failed for questions {q_ids[0]}-{q_ids[-1] if q_ids else 'N/A'}: {e}")
            batch_candidates = [[] for _ in batch]
            batch_scores = [{} for _ in batch]
        
        original_candidates = [copy.deepcopy(cands) for cands in batch_candidates]
        
        # Diagnostic: compute recall@50 before reranking (one-time, first batch only)
        # This helps understand retriever quality before reranking
        nonlocal diagnostic_recall_computed
        if not diagnostic_recall_computed and evaluator.ground_truth and batch_start == 0:
            recall_at_50_before_rerank = 0.0
            queries_with_gt = 0
            for local_idx, (q_id, _) in enumerate(batch):
                if q_id in evaluator.ground_truth:
                    queries_with_gt += 1
                    retrieved_web_ids = []
                    for c in batch_candidates[local_idx][:50]:
                        try:
                            doc_id = int(c.get("doc_id", 0))
                            if doc_id > 0:
                                retrieved_web_ids.append(doc_id)
                        except (ValueError, TypeError):
                            continue
                    recall_at_50_before_rerank += evaluator.recall_at_k(q_id, retrieved_web_ids, k=50)
            
            if queries_with_gt > 0:
                recall_at_50_before_rerank /= queries_with_gt
            else:
                recall_at_50_before_rerank = 0.0
                logger.info(
                    f"Diagnostic (first batch): Recall@50 before rerank = {recall_at_50_before_rerank:.4f} "
                    f"(computed over {queries_with_gt} queries with ground truth)"
                )
            
        reranked_batch = [cands[:k_final] for cands in batch_candidates]
        
        if reranker:
            rerank_inputs = [
                [dict(candidate) for candidate in candidates[:k_rerank]]
                for candidates in batch_candidates
            ]

            def _run_reranker_with_retry() -> List[List[Dict]]:
                attempts = 0
                while True:
                    try:
                        with reranker_lock:
                            return reranker.batch_rerank(
                                query_texts,
                                rerank_inputs,
                                top_k=k_final,
                                return_scores=False,
                            )
                    except RuntimeError as exc:
                        if _is_cuda_oom(exc) and attempts < reranker_oom_retries:
                            attempts += 1
                            logger.warning(
                                "Reranker OOM for questions %s-%s (attempt %s/%s). "
                                "Reducing batch size and retrying...",
                                q_ids[0] if q_ids else "N/A",
                                q_ids[-1] if q_ids else "N/A",
                                attempts,
                                reranker_oom_retries,
                            )
                            if torch and torch.cuda.is_available():  # type: ignore[attr-defined]
                                torch.cuda.empty_cache()
                            shrunk = getattr(reranker, "shrink_batch_size", lambda **_: False)()
                            if shrunk:
                                continue
                        logger.error(
                            "Batch reranking failed for questions %s-%s: %s",
                            q_ids[0] if q_ids else "N/A",
                            q_ids[-1] if q_ids else "N/A",
                            exc,
                        )
                        return rerank_inputs

            reranked_batch = _run_reranker_with_retry()
        
        for local_idx, (q_id, query_text) in enumerate(batch):
            candidates = batch_candidates[local_idx] if local_idx < len(batch_candidates) else []
            scores = batch_scores[local_idx] if local_idx < len(batch_scores) else {}
            candidates_before_rerank_list = original_candidates[local_idx] if local_idx < len(original_candidates) else []
            reranked_candidates = reranked_batch[local_idx] if local_idx < len(reranked_batch) else []
            
            log_entry_before = {
                "q_id": q_id,
                "query": query_text,
                "stage": "before_rerank",
                "candidates": [
                    {
                        "chunk_id": c["chunk_id"],
                        "doc_id": int(c.get("doc_id", 0)) if c.get("doc_id") else 0,
                        "score": c["score"],
                        "dense_score": c.get("dense_score", 0.0),
                        "bm25_score": c.get("bm25_score", 0.0)
                    }
                    for c in candidates[:k_retrieve]
                ]
            }
            batch_logs.append(log_entry_before)
            
            candidates_after_rerank = reranked_candidates if reranker else None
            
            if reranker and reranked_candidates:
                log_entry_after = {
                    "q_id": q_id,
                    "query": query_text,
                    "stage": "after_rerank",
                    "candidates": [
                        {
                            "chunk_id": c["chunk_id"],
                            "doc_id": int(c.get("doc_id", 0)) if c.get("doc_id") else 0,
                            "score": c.get("rerank_score", c.get("score", 0.0))
                        }
                        for c in reranked_candidates[:k_final]
                    ]
                }
                batch_logs.append(log_entry_after)
            
            final_candidates = reranked_candidates if reranker else candidates[:k_final]
            
            # Deduplicate by web_id: keep best chunk per document (same as submit.py)
            web_id_to_best_chunk = {}
            for candidate in final_candidates:
                try:
                    doc_id = int(candidate.get("doc_id", 0))
                    if doc_id <= 0:
                        continue
                    # Keep candidate with highest score for each web_id
                    if doc_id not in web_id_to_best_chunk:
                        web_id_to_best_chunk[doc_id] = candidate
                    else:
                        current_score = float(candidate.get("score", candidate.get("rerank_score", 0.0)))
                        best_score = float(web_id_to_best_chunk[doc_id].get("score", web_id_to_best_chunk[doc_id].get("rerank_score", 0.0)))
                        if current_score > best_score:
                            web_id_to_best_chunk[doc_id] = candidate
                except (ValueError, TypeError):
                    continue
            
            # If we still need more, fill from original candidates
            if len(web_id_to_best_chunk) < k_final:
                for candidate in candidates:
                    try:
                        doc_id = int(candidate.get("doc_id", 0))
                        if doc_id <= 0 or doc_id in web_id_to_best_chunk:
                            continue
                        web_id_to_best_chunk[doc_id] = candidate
                        if len(web_id_to_best_chunk) >= k_final:
                            break
                    except (ValueError, TypeError):
                        continue
            
            # Sort by score and take top-k
            deduped_candidates = sorted(
                web_id_to_best_chunk.values(),
                key=lambda c: float(c.get("score", c.get("rerank_score", 0.0))),
                reverse=True
            )[:k_final]
            
            # Safely convert doc_id to int, filtering out invalid values
            web_ids = []
            for c in deduped_candidates:
                try:
                    doc_id = int(c.get("doc_id", 0))
                    if doc_id > 0:
                        web_ids.append(doc_id)
                except (ValueError, TypeError):
                    continue
            # Fill remaining slots if needed (shouldn't happen after dedup, but safety check)
            while len(web_ids) < k_final:
                if web_ids:
                    web_ids.append(web_ids[-1])  # Duplicate last
                else:
                    web_ids.append(1)  # Fallback
            web_ids = web_ids[:k_final]
            batch_results[q_id] = web_ids
            
            failure_logger.log_retrieval_failure(
                q_id=q_id,
                query=query_text,
                retrieved_web_ids=web_ids,
                candidates_before_rerank=candidates_before_rerank_list,
                candidates_after_rerank=candidates_after_rerank,
                k=k_final
            )
        
        return batch_results, batch_logs, len(batch)
    
    batches = [
        (start, questions[start:start + retrieval_batch_size])
        for start in range(0, total_questions, retrieval_batch_size)
    ]
    
    with ThreadPoolExecutor(max_workers=num_workers, thread_name_prefix="eval_worker") as executor:
        future_to_batch = {
            executor.submit(process_batch, (batch_start, batch)): (batch_start, batch)
            for batch_start, batch in batches
        }
        
        for future in as_completed(future_to_batch):
            batch_start, batch = future_to_batch[future]
            try:
                batch_results, batch_logs, batch_size = future.result(timeout=600.0)
                results.update(batch_results)
                candidate_logs.extend(batch_logs)
                processed += batch_size
                
                current_time = time.time()
                should_log = False
                if processed == 1:
                    should_log = True
                elif processed < 50 and processed % 10 == 0:
                    should_log = True
                elif processed % 50 == 0:
                    should_log = True
                elif (current_time - last_log_time) > 60:
                    should_log = True
                
                if should_log:
                    elapsed = current_time - start_time
                    rate = processed / elapsed if elapsed > 0 else 0
                    remaining = (total_questions - processed) / rate if rate > 0 else 0
                    logger.info(
                        f"Progress: {processed}/{total_questions} questions "
                        f"({processed*100/total_questions:.1f}%), "
                        f"elapsed: {elapsed/60:.1f}min, "
                        f"rate: {rate:.2f} q/s, "
                        f"ETA: {remaining/60:.1f}min"
                    )
                    sys.stdout.flush()
                    last_log_time = current_time
                
                if progress_bar:
                    progress_bar.update(batch_size)
            except Exception as exc:
                logger.error(f"Batch {batch_start} failed: {exc}")
                processed += len(batch)
                if progress_bar:
                    progress_bar.update(len(batch))
    
    if progress_bar:
        progress_bar.close()
    
    elapsed_time = time.time() - start_time
    avg_time_per_question = elapsed_time / len(questions) if questions else 0
    logger.info(
        f"✓ Processed {len(questions)} questions in {elapsed_time/60:.1f} minutes "
        f"({elapsed_time:.1f}s total, {avg_time_per_question:.2f}s per question)"
    )
    
    # evaluate if ground truth available
    metrics = {}
    if evaluator.ground_truth:
        logger.info("Computing metrics...")
        eval_metrics = config["evaluation"]["metrics"]
        metrics = evaluator.evaluate(results, metrics=eval_metrics)
        logger.info(f"Hit@5: {metrics.get('hit@5', 0):.4f}")
        logger.info(f"Recall@5: {metrics.get('recall@5', 0):.4f}")
        logger.info(f"MRR: {metrics.get('mrr', 0):.4f}")
    else:
        logger.info(
            "No ground truth provided. Metrics will not be computed. "
            "To enable evaluation, specify ground truth via:\n"
            "  - Command line: --ground_truth <path_to_ground_truth.json>\n"
            "  - Config file: evaluation.ground_truth_path in configs/base.yaml\n"
            "  Format: JSON file with {\"q_id\": [web_id, ...]} mapping"
        )
    
    # save report
    timestamp = get_timestamp()
    report_path = Path(reports_dir) / f"report_{timestamp}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    report = {
        "timestamp": timestamp,
        "config": {
            "k_retrieve": k_retrieve,
            "k_rerank": k_rerank,
            "k_final": k_final,
            "use_reranker": use_reranker,
            "bm25_backend": models_config["bm25"]["backend"],
            "retrieval_batch_size": retrieval_batch_size,
            "enhance_numerics": retrieval_config.get("enhance_numerics", True),
            "reranker_model": reranker_config["model_name"] if use_reranker else None
        },
        "metrics": metrics,
        "num_queries": len(questions),
        "processing_time_seconds": elapsed_time
    }
    
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"Report saved to {report_path}")
    
    # save candidate logs
    if config["evaluation"].get("save_candidate_logs", True):
        log_path = Path(logs_dir) / f"candidates_{timestamp}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            for log_entry in candidate_logs:
                f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
        logger.info(f"Candidate logs saved to {log_path}")
    
    # save failure logs
    failure_summary = failure_logger.get_failure_summary()
    if failure_summary["total"] > 0:
        failure_path = Path(logs_dir) / f"failures_{timestamp}.json"
        failure_logger.save_failures(str(failure_path))
        logger.warning(f"Found {failure_summary['total']} retrieval failures")
        logger.info(f"Failure summary: {failure_summary}")
        
        # add failure summary to report
        report["failure_summary"] = failure_summary
    
    return results, metrics


if __name__ == "__main__":
    main()
