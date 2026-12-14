"""E4: how sensitive is hybrid retrieval to sub-chunk size, and does a cross-encoder reranker help?

One command runs every configuration on the SAME questions and prints one table, with paired
differences against the baseline (hybrid, 500-character chunks, no reranker).

    python src/run_e4.py --questions data/eval/questions_all.jsonl

Configurations
    size-300, size-500 (baseline), size-800   hybrid retrieval, overlap fixed at 80 characters
    rerank-500                                baseline + cross-encoder over the top --rerank-n chunks
Only one thing changes at a time. Changing the chunk size recomputes the embeddings
(about 1-2 minutes per size on a laptop CPU); they are cached afterwards.
Reranking runs the cross-encoder on rerank-n chunks per question: 98 questions x 20 chunks.
The first run downloads the reranker model (BAAI/bge-reranker-v2-m3, ~2 GB).

Output: results/e4_<name>.json per configuration (section ids and metrics only) and
results/e4_summary.md. Nothing in them contains textbook text.
"""
import argparse
import json
from pathlib import Path

from chunking import build_chunks
from evaluate import evaluate, load_questions, paired_bootstrap_diff
from index import build_index, load_jsonl, make_embedder
from pipeline import DEFAULTS
from rerank import make_reranker


def run_config(name, sections, questions, embedder, reranker, args, max_chars):
    chunks = build_chunks(sections, max_chars, args.overlap)
    index = build_index(chunks, embedder, False, args.index_dir)
    index.reranker, index.rerank_n = reranker, args.rerank_n
    res = evaluate(index, questions, "hybrid", args.top_sections, args.n_chunks, args.rrf_k)
    res["config"] = {"name": name, "mode": "hybrid", "model": args.model, "max_chars": max_chars,
                     "overlap": args.overlap, "rerank": args.rerank if reranker else "none",
                     "rerank_n": args.rerank_n if reranker else None, "n_chunks": len(chunks)}
    res["scores_per_question"] = res.pop("_scores")
    out = Path(args.results_dir) / f"e4_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  done {name}: {len(chunks)} chunks, hit@1 {res['metrics']['hit@1']['mean']:.3f}", flush=True)
    return res


def fmt(m):
    return f"{m['mean']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"


def by_style(res, questions, metric="hit@1"):
    styles = {q["id"]: q.get("style") for q in questions}
    scores = dict(zip([r["id"] for r in res["per_question"]], res["scores_per_question"][metric]))
    out = {}
    for s in sorted({v for v in styles.values() if v}):
        vals = [scores[i] for i in scores if styles[i] == s]
        out[s] = (len(vals), sum(vals) / len(vals))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sections", default=DEFAULTS["sections"])
    p.add_argument("--questions", default="data/eval/questions_all.jsonl")
    p.add_argument("--index-dir", default=DEFAULTS["index_dir"])
    p.add_argument("--results-dir", default="results")
    p.add_argument("--model", default=DEFAULTS["model"], help="embedding model, or 'hash' for offline tests")
    p.add_argument("--rerank", default="BAAI/bge-reranker-v2-m3", help="reranker model, or 'lexical' for tests")
    p.add_argument("--rerank-n", type=int, default=20)
    p.add_argument("--sizes", type=int, nargs="+", default=[300, 500, 800])
    p.add_argument("--baseline-size", type=int, default=500)
    p.add_argument("--overlap", type=int, default=DEFAULTS["overlap"])
    p.add_argument("--top-sections", type=int, default=DEFAULTS["top_sections"])
    p.add_argument("--n-chunks", type=int, default=DEFAULTS["n_chunks"])
    p.add_argument("--rrf-k", type=int, default=DEFAULTS["rrf_k"])
    p.add_argument("--skip-rerank", action="store_true")
    args = p.parse_args()

    sections = load_jsonl(args.sections)
    questions = load_questions(args.questions)
    embedder = make_embedder(args.model)
    results = {}
    for size in args.sizes:
        results[f"size-{size}"] = run_config(f"size-{size}", sections, questions, embedder, None, args, size)
    if not args.skip_rerank:
        results[f"rerank-{args.baseline_size}"] = run_config(
            f"rerank-{args.baseline_size}", sections, questions, embedder, make_reranker(args.rerank),
            args, args.baseline_size)

    base_name = f"size-{args.baseline_size}"
    if base_name not in results:
        raise SystemExit(f"--sizes must include the baseline size {args.baseline_size}")
    base = results[base_name]

    lines = [f"# E4 summary (n = {len(questions)} questions, hybrid, overlap {args.overlap}, embeddings {args.model})", "",
             "Differences are paired over the same questions, versus the baseline "
             f"`{base_name}`; 95% bootstrap interval in brackets. An interval that includes 0 means "
             "the difference is not clearly different from noise.", "",
             "| Config | chunks | hit@1 | hit@3 | MRR | Δ hit@1 vs baseline | Δ MRR vs baseline |",
             "|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        if name == base_name:
            d1 = dm = "baseline"
        else:
            a = paired_bootstrap_diff(r["scores_per_question"]["hit@1"], base["scores_per_question"]["hit@1"])
            b = paired_bootstrap_diff(r["scores_per_question"]["mrr"], base["scores_per_question"]["mrr"])
            d1 = f"{a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]"
            dm = f"{b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}]"
        m = r["metrics"]
        lines.append(f"| {name} | {r['config']['n_chunks']} | {fmt(m['hit@1'])} | {fmt(m['hit@3'])} | "
                     f"{fmt(m['mrr'])} | {d1} | {dm} |")
    lines += ["", "hit@1 by question type (no intervals; small groups):", "",
              "| Config | " + " | ".join(sorted(by_style(base, questions))) + " |",
              "|---|" + "---|" * len(by_style(base, questions))]
    for name, r in results.items():
        st = by_style(r, questions)
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f} (n={n})" for n, v in st.values()) + " |")
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    (Path(args.results_dir) / "e4_summary.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
