#!/usr/bin/env python3
"""
Simple BM25-only evaluation pipeline.
Reranker is optional.
FAISS and HybridRetriever are removed.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import csv
csv.field_size_limit(min(2**31 - 1, 10 * 1024 * 1024))

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import yaml
from src.utils import logger, get_timestamp, resolve_device
from src.query_validator import validate_and_clean_questions
from src.retriever_bm25s_impl import BM25sWrapper
from src.evaluator import RetrievalEvaluator
from src.failure_logger import FailureLogger
from src.reranker import Reranker
from src.reranker_ensemble import RerankerEnsemble


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_questions(csv_path: str) -> list[tuple[int, str]]:
    questions = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q_id = int(row.get("q_id", 0))
            query = row.get("query", "").strip()
            if q_id and query:
                questions.append((q_id, query))
    return questions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--mode", default="retriever", choices=["retriever", "retriever+reranker"])
    parser.add_argument("--ground_truth")
    parser.add_argument("--questions")
    args = parser.parse_args()

    # --- load configs ---
    # Load config files
    config = load_yaml(args.config)
    models_cfg = load_yaml(project_root / "configs" / "models.yaml")

    # --- select questions file ---
    questions_path = args.questions or config["data"]["raw_questions"]

    logger.info(f"Reading questions from {questions_path}")
    questions = read_questions(questions_path)
    logger.info(f"Loaded: {len(questions)} questions")

    questions, stats = validate_and_clean_questions(questions)
    logger.info(f"Valid: {stats['valid']}, cleaned: {stats['cleaned']}, removed: {stats['removed']}")

    # --- RETRIEVAL CONFIG ---
    retrieval_config = config["retrieval"]
    k_retrieve = retrieval_config["k_retrieve"]
    k_final = retrieval_config["k_final"]
    k_rerank = retrieval_config.get("k_rerank", min(k_retrieve, 20))

    # --- BM25 CONFIG ---
    bm25_dir = config["indexes"]["bm25_dir"]
    bm25_corpus_override = retrieval_config.get("bm25_corpus_path")

    # Determine final path to chunks.jsonl
    bm25_path = bm25_corpus_override or str(Path(bm25_dir) / "chunks.jsonl")

    logger.info("Loading BM25-only retriever...")
    logger.info(f"BM25 corpus path = {bm25_path}")

    # Safety check
    assert isinstance(bm25_path, str), f"bm25_path must be string, got: {type(bm25_path)}"

    # --- Initialize BM25 retriever (correct signature) ---
    retriever = BM25sWrapper(
        bm25_corpus_path=bm25_path,   # <-- first argument: string path
        k_retrieve=k_retrieve         # <-- second argument: int
    )

    # --- reranker optional ---
    use_reranker = args.mode == "retriever+reranker"
    reranker = None

    if use_reranker:
        reranker_cfg = models_cfg["reranker"]
        reranker = Reranker(
            model_name=reranker_cfg["model_name"],
            device=resolve_device("cpu"),
            batch_size=reranker_cfg.get("batch_size", 8),
        )
        logger.info(f"Reranker loaded: {reranker_cfg['model_name']}")

    # --- evaluator ---
    evaluator = RetrievalEvaluator()

    gt_path = args.ground_truth or config.get("evaluation", {}).get("ground_truth_path")
    if gt_path:
        gt_path = Path(gt_path)
        if gt_path.exists():
            evaluator.load_ground_truth(str(gt_path))
            logger.info(f"Loaded ground truth for {len(evaluator.ground_truth)} queries")
        else:
            logger.warning("Ground truth not found — metrics unavailable")

    failure_logger = FailureLogger(evaluator.ground_truth)

    # --- main loop ---
    logger.info("Starting evaluation...")
    t0 = time.time()

    results = {}
    candidate_logs = []

    batch_size = 16
    total = len(questions)

    for i in range(0, total, batch_size):
        batch = questions[i : i + batch_size]
        q_ids = [q for q, _ in batch]
        texts = [q for _, q in batch]

        try:
            retrieved, scores = retriever.retrieve_batch(texts, k=k_retrieve, return_scores=True)
        except Exception as e:
            logger.error(f"Batch failed {q_ids[0]}–{q_ids[-1]}: {e}")
            continue

        for idx, (q_id, query_text) in enumerate(batch):
            cands = retrieved[idx][:k_retrieve]

            candidate_logs.append({
                "q_id": q_id,
                "query": query_text,
                "stage": "before_rerank",
                "candidates": [{
                    "chunk_id": c["chunk_id"],
                    "doc_id": c["doc_id"],
                    "score": c["bm25_score"],
                    "bm25_score": c["bm25_score"],
                    "dense_score": c.get("dense_score", 0.0),
                } for c in cands]
            })

            # ---- reranking ----
            final_cands = cands
            if reranker:
                logger.info(f"Reranking q_id={q_id}")
                final_cands = reranker.rerank_single(query_text, cands, top_k=k_final)

                candidate_logs.append({
                    "q_id": q_id,
                    "query": query_text,
                    "stage": "after_rerank",
                    "candidates": [{
                        "chunk_id": c["chunk_id"],
                        "doc_id": c["doc_id"],
                        "score": c["score"]
                    } for c in final_cands]
                })

            # dedupe by doc_id
            best = {}
            for c in final_cands:
                did = int(c["doc_id"])
                score = float(c.get("score", c.get("bm25_score", 0)))
                if did not in best or score > best[did]["score"]:
                    best[did] = {"doc_id": did, "score": score}

            web_ids = sorted(best.values(), key=lambda x: x["score"], reverse=True)
            web_ids = [x["doc_id"] for x in web_ids][:k_final]

            if len(web_ids) < k_final:
                web_ids += [web_ids[-1]] * (k_final - len(web_ids))

            results[q_id] = web_ids

            failure_logger.log_retrieval_failure(
                q_id=q_id,
                query=query_text,
                retrieved_web_ids=web_ids,
                candidates_before_rerank=cands,
                candidates_after_rerank=final_cands if reranker else None,
                k=k_final,
            )

    elapsed = time.time() - t0
    logger.info(f"Done in {elapsed:.2f}s ({elapsed/len(questions):.4f}s per query)")

    # --- metrics ---
    metrics = {}
    if evaluator.ground_truth:
        metrics_cfg = config["evaluation"]["metrics"]
        metrics = evaluator.evaluate(results, metrics_cfg)
        logger.info(json.dumps(metrics, indent=2))
    else:
        logger.warning("No ground truth → metrics skipped")

    # --- save ---
    ts = get_timestamp()

    report_path = Path(config["outputs"]["reports_dir"]) / f"report_{ts}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "time": ts,
            "num_queries": len(questions),
            "metrics": metrics,
            "config": {
                "k_retrieve": k_retrieve,
                "k_final": k_final,
                "use_reranker": use_reranker,
            }
        }, f, ensure_ascii=False, indent=2)

    logs_path = Path(config["outputs"]["logs_dir"]) / f"candidates_{ts}.jsonl"
    logs_path.parent.mkdir(parents=True, exist_ok=True)
    with open(logs_path, "w", encoding="utf-8") as f:
        for row in candidate_logs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info(f"Report saved: {report_path}")
    logger.info(f"Candidates saved: {logs_path}")


if __name__ == "__main__":
    main()