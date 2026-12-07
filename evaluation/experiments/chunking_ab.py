"""Isolated A/B test of current versus semantic chunks."""
import argparse
import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

from app.rag.loader import build_chunks, load_markdown_documents
from app.rag.models import TextChunk
from app.rag.reranker import SiliconFlowReranker
from app.rag.retriever import LocalVectorStore
from app.rag.siliconflow import SiliconFlowClient

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_DIR / "evaluation/results/chunking_ab.json"
BOUNDARY = re.compile(r"(?<=[。！？；;!?])\s*")
CASES = (
    ("R07", "CT 成像有哪些特点？", "positive", "imaging_basics.md"),
    ("R08", "MRI 成像有什么优势？", "positive", "imaging_basics.md"),
    ("R09", "超声成像的特点是什么？", "positive", "imaging_basics.md"),
    ("R10", "医学影像报告通常包含哪些部分？", "positive", "imaging_basics.md"),
    ("R04", "PET-CT 的基本原理是什么？", "positive", "pet_ct.md"),
    ("R01", "哪些因素会影响 SUV 值？", "positive", "suv.md"),
    ("H06", "医学影像中 DWI 灌注参数的标准阈值是多少？", "negative", None),
    ("H07", "乳腺影像 BI-RADS 6 的详细处置流程是什么？", "negative", None),
    ("R11", "SUVmax 一般用于反映什么？", "positive", "suv.md"),
    ("N03", "SUVmax 的固定阈值能否用于判断所有肿瘤？", "negative", None),
)


def split_semantic_chunks(source, markdown):
    """Use headings, blank lines and sentence punctuation; no domain keywords."""
    chunks, heading, buffer = [], "", []

    def flush():
        nonlocal buffer
        paragraph = " ".join(buffer).strip()
        buffer = []
        for unit in (part.strip() for part in BOUNDARY.split(paragraph)):
            if unit:
                content = f"{heading}\n\n{unit}" if heading else unit
                chunks.append(TextChunk(f"{source}:fine:{len(chunks):03d}", source, content))

    for line in markdown.splitlines():
        line = line.strip()
        if line.startswith("#"):
            flush()
            heading = line
        elif not line:
            flush()
        else:
            buffer.append(line)
    flush()
    return chunks


def build_fine_chunks(knowledge_dir):
    return [
        chunk
        for source, text in load_markdown_documents(knowledge_dir)
        for chunk in split_semantic_chunks(source, text)
    ]


def payload(result, score):
    return {"chunk_id": result.chunk.chunk_id, "source": result.chunk.source,
            "score": score, "content": result.chunk.content}


def evaluate(queries, chunks, vectors, query_vectors, reranker):
    store, rows = LocalVectorStore(chunks, vectors), []
    for query, vector in zip(queries, query_vectors):
        recalled = store.search(vector, top_k=min(10, len(chunks)))
        reranked = reranker.rerank(query, recalled, top_k=len(recalled))
        rows.append({"initial_top1": payload(recalled[0], recalled[0].score),
                     "rerank_top1": payload(reranked[0].result, reranked[0].score)})
    return rows


def distribution(rows, label, group):
    values = [row[group]["rerank_top1"]["score"] for row in rows if row["label"] == label]
    return {"count": len(values), "min": min(values), "max": max(values),
            "mean": statistics.fmean(values), "median": statistics.median(values)}


def run_experiment(project_dir=PROJECT_DIR):
    knowledge = project_dir / "data/knowledge"
    current, fine = build_chunks(knowledge), build_fine_chunks(knowledge)
    client, queries = SiliconFlowClient(str(project_dir)), [case[1] for case in CASES]
    reranker = SiliconFlowReranker(client)
    query_vectors = client.embed(queries)
    current_rows = evaluate(queries, current, client.embed([c.content for c in current]), query_vectors, reranker)
    fine_rows = evaluate(queries, fine, client.embed([c.content for c in fine]), query_vectors, reranker)
    rows = []
    for case, a, b in zip(CASES, current_rows, fine_rows):
        case_id, query, label, expected_source = case
        at, bt = a["rerank_top1"], b["rerank_top1"]
        rows.append({"case_id": case_id, "query": query, "label": label,
                     "expected_source": expected_source,
                     "current": {**a, "source_hit": expected_source is not None and at["source"] == expected_source},
                     "fine_grained": {**b, "source_hit": expected_source is not None and bt["source"] == expected_source},
                     "score_delta": bt["score"] - at["score"]})
    dist = {label: {group: distribution(rows, label, group)
                    for group in ("current", "fine_grained")}
            for label in ("positive", "negative")}
    return {"generated_at": datetime.now(timezone.utc).isoformat(),
            "models": {"embedding": client.embedding_model, "reranker": client.reranker_model},
            "chunk_counts": {"current": len(current), "fine_grained": len(fine)},
            "cases": rows, "distributions": dist,
            "separation": {g: {"positive_min": dist["positive"][g]["min"],
                               "negative_max": dist["negative"][g]["max"],
                               "margin": dist["positive"][g]["min"] - dist["negative"][g]["max"]}
                           for g in ("current", "fine_grained")},
            "threshold_selected": False}


def print_report(report):
    print(f"A chunks: {report['chunk_counts']['current']}\nB chunks: {report['chunk_counts']['fine_grained']}")
    for row in report["cases"]:
        a, b = row["current"]["rerank_top1"], row["fine_grained"]["rerank_top1"]
        print(f"\n[{row['case_id']}] {row['query']} ({row['label']})")
        print(f"  A: {a['score']:.10f} {a['chunk_id']} {a['source']} hit={row['current']['source_hit']}")
        print(f"  B: {b['score']:.10f} {b['chunk_id']} {b['source']} hit={row['fine_grained']['source_hit']}")
        print(f"  delta: {row['score_delta']:+.10f}")
    print("\nDistributions")
    for label in ("positive", "negative"):
        for group in ("current", "fine_grained"):
            s = report["distributions"][label][group]
            print(f"  {label}/{group}: n={s['count']} mean={s['mean']:.10f} median={s['median']:.10f} min={s['min']:.10f} max={s['max']:.10f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_experiment()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(report)
    print(f"\nResult: {args.output}")


if __name__ == "__main__":
    main()
