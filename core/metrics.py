"""Calculate transcription, retrieval, summary, and processing metrics."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple


# Speech recognition

def evaluate_transcription(
    reference: str,
    hypothesis: str,
) -> Dict[str, float]:
    """Compare reference and predicted transcripts using WER and CER."""
    try:
        import jiwer
        wer_score = jiwer.wer(reference, hypothesis)
        cer_score = jiwer.cer(reference, hypothesis)
        return {
            "wer": round(float(wer_score), 4),
            "cer": round(float(cer_score), 4),
        }
    except ImportError:
        pass

    # Use a local fallback if jiwer is unavailable.
    wer = _levenshtein_rate(reference.split(), hypothesis.split())
    cer = _levenshtein_rate(list(reference), list(hypothesis))
    return {"wer": round(wer, 4), "cer": round(cer, 4)}


def _levenshtein_rate(ref: list, hyp: list) -> float:
    """Return edit distance as a fraction of the reference length."""
    if not ref:
        return 0.0 if not hyp else 1.0
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            temp = dp[j]
            if ref[i - 1] == hyp[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = temp
    return dp[m] / n


# Retrieval

def evaluate_retrieval(
    queries: List[str],
    relevant_doc_ids: List[List[str]],
    retrieved_doc_ids: List[List[str]],
    k: int = 5,
) -> Dict[str, float]:
    """Calculate Recall@k and mean reciprocal rank for retrieval results."""
    n = len(queries)
    if n == 0:
        return {"recall_at_k": 0.0, "mrr": 0.0}

    recall_sum = 0.0
    rr_sum = 0.0

    for rel_ids, ret_ids in zip(relevant_doc_ids, retrieved_doc_ids):
        rel_set = set(rel_ids)
        top_k = ret_ids[:k]

        hits = sum(1 for doc_id in top_k if doc_id in rel_set)
        recall_sum += hits / len(rel_set) if rel_set else 0.0

        rr = 0.0
        for rank, doc_id in enumerate(ret_ids, start=1):
            if doc_id in rel_set:
                rr = 1.0 / rank
                break
        rr_sum += rr

    return {
        f"recall_at_{k}": round(recall_sum / n, 4),
        "mrr": round(rr_sum / n, 4),
    }


# Summarization

def evaluate_summary(
    reference_points: List[str],
    summary: str,
) -> Dict[str, float]:
    """Measure reference-point coverage and word overlap with a summary."""
    summary_tokens = set(summary.lower().split())
    ref_text = " ".join(reference_points).lower()
    ref_tokens = set(ref_text.split())

    # Count reference points that share at least one word with the summary.
    covered = sum(
        1 for point in reference_points
        if any(tok in summary_tokens for tok in point.lower().split())
    )
    coverage = covered / len(reference_points) if reference_points else 0.0

    # Calculate unigram overlap.
    if not ref_tokens or not summary_tokens:
        rouge1 = 0.0
    else:
        tp = len(ref_tokens & summary_tokens)
        precision = tp / len(summary_tokens)
        recall = tp / len(ref_tokens)
        rouge1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

    return {
        "coverage": round(coverage, 4),
        "rouge1_f1": round(rouge1, 4),
    }


# Action-item extraction

def evaluate_action_items(
    reference_tasks: List[str],
    extracted_tasks: List[str],
    similarity_threshold: float = 0.5,
) -> Dict[str, float]:
    """Score extracted tasks against references using word overlap."""
    def _jaccard(a: str, b: str) -> float:
        sa, sb = set(a.lower().split()), set(b.lower().split())
        if not sa and not sb:
            return 1.0
        return len(sa & sb) / len(sa | sb)

    def _is_match(ref: str, ext: str) -> bool:
        return _jaccard(ref, ext) >= similarity_threshold

    tp = 0
    matched_refs: set = set()

    for ext in extracted_tasks:
        for i, ref in enumerate(reference_tasks):
            if i not in matched_refs and _is_match(ref, ext):
                tp += 1
                matched_refs.add(i)
                break

    precision = tp / len(extracted_tasks) if extracted_tasks else 0.0
    recall = tp / len(reference_tasks) if reference_tasks else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


# Processing efficiency

class ProcessingTimer:
    """Measure how long a processing stage takes."""

    def __init__(self, label: str):
        self.label = label
        self.elapsed: float = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start


def compute_processing_rate(
    audio_duration_seconds: float,
    processing_seconds: float,
) -> Dict[str, float]:
    """Return processing seconds per minute of audio."""
    if audio_duration_seconds <= 0:
        return {"sec_per_audio_min": 0.0}
    rate = processing_seconds / (audio_duration_seconds / 60.0)
    return {"sec_per_audio_min": round(rate, 2)}


def estimate_api_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = "openai/gpt-oss-120b",
) -> Dict[str, float]:
    """Estimate API cost in USD using the listed per-1,000-token rates."""
    PRICE_TABLE: Dict[str, Tuple[float, float]] = {
        "openai/gpt-oss-120b": (0.0009, 0.0009),
        "openai/gpt-oss-20b":  (0.0002, 0.0002),
    }
    in_price, out_price = PRICE_TABLE.get(model, (0.001, 0.001))
    cost = (input_tokens / 1000) * in_price + (output_tokens / 1000) * out_price
    return {
        "estimated_usd": round(cost, 6),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
