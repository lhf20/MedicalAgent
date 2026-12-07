"""Fine-grained rerank calibration; never calls Agent or answer generation."""
import argparse, hashlib, json, statistics
from datetime import datetime, timezone
from pathlib import Path
from app.rag.reranker import SiliconFlowReranker
from app.rag.retriever import LocalVectorStore
from app.rag.siliconflow import SiliconFlowClient
from evaluation.experiments.chunking_ab import build_fine_chunks

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = PROJECT_DIR / "evaluation/datasets/threshold_calibration.json"
DEFAULT_OUTPUT = PROJECT_DIR / "evaluation/results/threshold_calibration.json"
THRESHOLDS = (0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50)

def distribution(rows):
    values = [row["rerank_top1_score"] for row in rows]
    return {"count": len(values), "min": min(values) if values else None,
            "max": max(values) if values else None,
            "mean": statistics.fmean(values) if values else None,
            "median": statistics.median(values) if values else None}

def ratio(a, b):
    return a / b if b else 0.0

def compact(rows):
    return [{"case_id": r["case_id"], "query": r["query"],
             "negative_type": r.get("negative_type"), "score": r["rerank_top1_score"],
             "top1_chunk_id": r["top1_chunk_id"], "top1_source": r["top1_source"]}
            for r in rows]

def analyze_threshold(rows, threshold):
    tp = [r for r in rows if r["label"] == "positive" and r["rerank_top1_score"] >= threshold]
    fn = [r for r in rows if r["label"] == "positive" and r["rerank_top1_score"] < threshold]
    tn = [r for r in rows if r["label"] == "negative" and r["rerank_top1_score"] < threshold]
    fp = [r for r in rows if r["label"] == "negative" and r["rerank_top1_score"] >= threshold]
    return {"threshold": threshold, "tp": len(tp), "fp": len(fp), "tn": len(tn), "fn": len(fn),
            "accuracy": ratio(len(tp) + len(tn), len(rows)),
            "positive_recall": ratio(len(tp), len(tp) + len(fn)),
            "negative_recall": ratio(len(tn), len(tn) + len(fp)),
            "precision": ratio(len(tp), len(tp) + len(fp)),
            "false_positive_rate": ratio(len(fp), len(fp) + len(tn)),
            "false_negative_rate": ratio(len(fn), len(fn) + len(tp)),
            "false_positive_cases": compact(fp), "false_negative_cases": compact(fn)}

def run_calibration(dataset, project_dir=PROJECT_DIR):
    chunks = build_fine_chunks(project_dir / "data/knowledge")
    chunk_manifest = "\n".join(
        f"{chunk.chunk_id}\t{chunk.source}\t{chunk.content}" for chunk in chunks
    )
    client = SiliconFlowClient(str(project_dir))
    queries = [c["query"] for c in dataset["cases"]]
    store = LocalVectorStore(chunks, client.embed([c.content for c in chunks]))
    reranker, rows = SiliconFlowReranker(client), []
    for case, vector in zip(dataset["cases"], client.embed(queries)):
        recalled = store.search(vector, top_k=min(10, len(chunks)))
        top = reranker.rerank(case["query"], recalled, top_k=len(recalled))[0]
        expected = case.get("expected_sources", [])
        rows.append({"case_id": case["id"], "query": case["query"], "label": case["label"],
                     "positive_type": case.get("positive_type"),
                     "negative_type": case.get("negative_type"), "expected_sources": expected,
                     "initial_top1_score": recalled[0].score, "rerank_top1_score": top.score,
                     "top1_chunk_id": top.result.chunk.chunk_id, "top1_source": top.result.chunk.source,
                     "top1_chunk_content": top.result.chunk.content,
                     "source_hit": top.result.chunk.source in expected})
    positive = [r for r in rows if r["label"] == "positive"]
    hard_positive = [r for r in positive if r["positive_type"] == "hard"]
    negative = [r for r in rows if r["label"] == "negative"]
    hard = [r for r in negative if r["negative_type"] == "hard"]
    easy = [r for r in negative if r["negative_type"] == "easy"]
    analyses = [analyze_threshold(rows, t) for t in THRESHOLDS]
    return {"generated_at": datetime.now(timezone.utc).isoformat(), "dataset": dataset["name"],
            "dataset_summary": {"total": len(rows), "positive": len(positive), "negative": len(negative),
                                "hard_positive": len(hard_positive),
                                "hard_negative": len(hard), "easy_negative": len(easy),
                                "fine_grained_chunks": len(chunks)},
            "chunking_provenance": {
                "module": "evaluation.experiments.chunking_ab",
                "function": "build_fine_chunks",
                "same_implementation_as_ab_group_b": True,
                "chunk_manifest_sha256": hashlib.sha256(chunk_manifest.encode("utf-8")).hexdigest(),
            },
            "models": {"embedding": client.embedding_model, "reranker": client.reranker_model},
            "distributions": {"positive": distribution(positive), "hard_positive": distribution(hard_positive),
                              "negative": distribution(negative),
                              "hard_negative": distribution(hard), "easy_negative": distribution(easy)},
            "overlap": {"positive_min": min(r["rerank_top1_score"] for r in positive),
                        "hard_negative_max": max(r["rerank_top1_score"] for r in hard),
                        "exists": max(r["rerank_top1_score"] for r in hard) >= min(r["rerank_top1_score"] for r in positive)},
            "scores_sorted_desc": sorted(rows, key=lambda r: r["rerank_top1_score"], reverse=True),
            "threshold_candidates": analyses,
            "false_positive_cases_by_threshold": {str(a["threshold"]): a["false_positive_cases"] for a in analyses},
            "false_negative_cases_by_threshold": {str(a["threshold"]): a["false_negative_cases"] for a in analyses},
            "threshold_selected": False}

def print_summary(report):
    s, d = report["dataset_summary"], report["distributions"]
    print(f"Cases: positive={s['positive']} hard_positive={s['hard_positive']} negative={s['negative']} hard_negative={s['hard_negative']} easy_negative={s['easy_negative']}")
    for name in ("positive", "hard_positive", "negative", "hard_negative", "easy_negative"):
        x = d[name]
        print(f"{name}: n={x['count']} min={x['min']:.10f} max={x['max']:.10f} mean={x['mean']:.10f} median={x['median']:.10f}")
    print("\nthreshold  TP FP TN FN  accuracy pos_recall neg_recall precision FPR FNR")
    for x in report["threshold_candidates"]:
        print(f"{x['threshold']:<10.2f}{x['tp']:>3}{x['fp']:>3}{x['tn']:>3}{x['fn']:>3}  {x['accuracy']:.4f}   {x['positive_recall']:.4f}     {x['negative_recall']:.4f}     {x['precision']:.4f}  {x['false_positive_rate']:.4f} {x['false_negative_rate']:.4f}")

def main():
    parser = argparse.ArgumentParser(description="Fine-grained threshold calibration")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_calibration(json.loads(args.dataset.read_text(encoding="utf-8")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"\nResult: {args.output}")

if __name__ == "__main__":
    main()
