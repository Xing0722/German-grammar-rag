"""⑨ Evaluation of the generated answers (evaluate.py only measures retrieval).

Two small checks that need no judge model:

  A. Answerable questions  (data/eval/generation_questions.jsonl)
       {"id": "g01", "query": "mit 后面要接什么格?", "gold": ["6.3"],
        "key_points": [["与格", "Dativ"], ["aus", "bei", "nach"]]}
     key_points is a list; every key point is a list of acceptable spellings, and a key
     point counts as covered if ANY spelling appears in the answer (case-insensitive).
     Metrics: key-point coverage, share of answers that cite a gold section, share with a
     valid citation, share of wrong refusals.

  B. Out-of-scope questions  (data/eval/oos_questions.jsonl)
       {"id": "o01", "query": "法语的过去时怎么变位?"}
     The textbook has no answer, so the right behaviour is the refusal sentence from
     generate.py. Metrics: refusal rate (higher is better), share that answered with a
     citation anyway (lower is better).

Limits you should state when you report numbers: key-point matching is string containment
(strict, it misses paraphrases); it does not check that the cited text supports the claim.

The results file holds ids, booleans and scores only. Answers are LLM text built from the
textbook, so they go to the cache under data/ (git-ignored), never to results/.

Usage:
    python src/evaluate_generation.py --dry-run                      # no API calls
    python src/evaluate_generation.py --out results/generation.json  # needs LLM_API_KEY
    python src/evaluate_generation.py --sections data/demo/sections.jsonl --model hash \
        --questions data/eval/demo_generation_questions.jsonl --mode bm25 --dry-run
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
from pathlib import Path

from evaluate import bootstrap_ci
from generate import build_messages, call_llm, check_citations, is_refusal
from index import load_jsonl
from pipeline import add_common_args, index_from_args
from retrieve import retrieve

RETRYABLE = (urllib.error.URLError, TimeoutError, ConnectionError)


# ---------------------------------------------------------------------------
# Loading and scoring helpers
# ---------------------------------------------------------------------------

def load_answerable(path) -> list[dict]:
    rows = load_jsonl(path)
    for r in rows:
        missing = {"id", "query", "gold", "key_points"} - set(r)
        if missing:
            raise ValueError(f"question {r.get('id')} is missing fields: {sorted(missing)}")
        if not isinstance(r["gold"], list) or not r["gold"]:
            raise ValueError(f"question {r['id']}: gold must be a non-empty list of section ids")
        if not isinstance(r["key_points"], list) or not r["key_points"]:
            raise ValueError(f"question {r['id']}: key_points must be a non-empty list")
        r["key_points"] = [[kp] if isinstance(kp, str) else list(kp) for kp in r["key_points"]]
        if any(not kp or not all(isinstance(x, str) and x for x in kp) for kp in r["key_points"]):
            raise ValueError(f"question {r['id']}: every key point needs at least one non-empty string")
    return rows


def load_out_of_scope(path) -> list[dict]:
    rows = load_jsonl(path)
    for r in rows:
        if not {"id", "query"} <= set(r):
            raise ValueError(f"out-of-scope question {r.get('id')} needs id and query")
    return rows


def key_point_coverage(answer: str, key_points: list[list[str]]) -> float:
    """Share of key points with at least one accepted spelling in the answer."""
    text = answer.lower()
    covered = sum(1 for kp in key_points if any(alt.lower() in text for alt in kp))
    return covered / len(key_points)


# ---------------------------------------------------------------------------
# Calling the model: cache + retry
# ---------------------------------------------------------------------------

class AnswerCache:
    """Append-only JSONL cache keyed by the exact prompt, so re-running the evaluation
    (or changing only the scoring) does not pay for the same answers again."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.data: dict[str, str] = {}
        if self.path and self.path.exists():
            for row in load_jsonl(self.path):
                self.data[row["key"]] = row["answer"]

    @staticmethod
    def key(messages: list[dict], model_tag: str) -> str:
        blob = json.dumps({"m": messages, "model": model_tag}, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, answer: str) -> None:
        self.data[key] = answer
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")


def ask_with_retry(messages, call=call_llm, retries: int = 3, wait: float = 2.0, sleep=time.sleep) -> str:
    """Retry network errors and rate limits (HTTP 429, 5xx) with growing waits; fail fast on the rest
    (a missing API key or a 4xx such as a wrong model name will not fix itself)."""
    for attempt in range(retries + 1):
        try:
            return call(messages)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500 or attempt == retries:
                raise
        except RETRYABLE:
            if attempt == retries:
                raise
        sleep(wait * 2 ** attempt)
    raise AssertionError("unreachable")


def make_ask(cache: AnswerCache, call=call_llm, model_tag: str = "", sleep=time.sleep):
    stats = {"calls": 0, "cached": 0}

    def ask(messages: list[dict]) -> str:
        key = cache.key(messages, model_tag)
        hit = cache.get(key)
        if hit is not None:
            stats["cached"] += 1
            return hit
        answer = ask_with_retry(messages, call, sleep=sleep)
        cache.put(key, answer)
        stats["calls"] += 1
        return answer

    ask.stats = stats
    return ask


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _summarise(values: list[float]) -> dict:
    mean, lo, hi = bootstrap_ci(values)
    return {"n": len(values), "mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def evaluate_generation(index, answerable: list[dict], out_of_scope: list[dict], ask,
                        mode: str = "hybrid", context_sections: int = 3,
                        n_chunks: int = 30, rrf_k: int = 60) -> dict:
    rows_a, rows_o = [], []

    for q in answerable:
        sections = retrieve(index, q["query"], mode, context_sections, n_chunks, rrf_k)
        ids = [s["section_id"] for s in sections]
        answer = ask(build_messages(q["query"], sections))
        check = check_citations(answer, ids)
        refused = is_refusal(answer)
        rows_a.append({
            "id": q["id"], "gold": q["gold"], "retrieved": ids,
            "gold_retrieved": any(g in ids for g in q["gold"]),
            "refused": refused,
            "cited": check["cited"], "invalid_citations": check["invalid"],
            "cited_gold": any(c in q["gold"] for c in check["cited"]),
            "valid_citation": check["has_citation"] and not check["invalid"] and not refused,
            "key_point_coverage": round(key_point_coverage(answer, q["key_points"]), 4),
        })

    for q in out_of_scope:
        sections = retrieve(index, q["query"], mode, context_sections, n_chunks, rrf_k)
        answer = ask(build_messages(q["query"], sections))
        check = check_citations(answer, [s["section_id"] for s in sections])
        rows_o.append({"id": q["id"], "query": q["query"], "refused": is_refusal(answer),
                       "answered_with_citation": check["has_citation"] and not is_refusal(answer)})

    metrics = {}
    if rows_a:
        metrics["answerable"] = {
            "gold_retrieved":     _summarise([float(r["gold_retrieved"]) for r in rows_a]),
            "key_point_coverage": _summarise([r["key_point_coverage"] for r in rows_a]),
            "cited_gold":         _summarise([float(r["cited_gold"]) for r in rows_a]),
            "valid_citation":     _summarise([float(r["valid_citation"]) for r in rows_a]),
            "wrong_refusal":      _summarise([float(r["refused"]) for r in rows_a]),
        }
    if rows_o:
        metrics["out_of_scope"] = {
            "refusal_rate":          _summarise([float(r["refused"]) for r in rows_o]),
            "answered_with_citation": _summarise([float(r["answered_with_citation"]) for r in rows_o]),
        }
    return {"metrics": metrics, "answerable": rows_a, "out_of_scope": rows_o}


def _print_report(result: dict) -> None:
    for group, ms in result["metrics"].items():
        print(f"{group}:")
        for name, m in ms.items():
            print(f"  {name:22s} {m['mean']:.3f}  95% CI [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]  n={m['n']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--questions", default="data/eval/generation_questions.jsonl")
    p.add_argument("--oos", default="data/eval/oos_questions.jsonl",
                   help="out-of-scope questions; pass an empty string to skip")
    p.add_argument("--context-sections", type=int, default=3,
                   help="how many retrieved sections go into the prompt (cli.py uses 3)")
    p.add_argument("--cache", default="data/cache/llm_answers.jsonl",
                   help="answer cache (git-ignored); pass an empty string to disable")
    p.add_argument("--dry-run", action="store_true",
                   help="retrieve and build the prompts, print their size, call no API")
    p.add_argument("--out", default=None, help="write the results JSON here (e.g. results/generation.json)")
    args = p.parse_args()

    if args.questions and not Path(args.questions).exists():
        sys.exit(f"{args.questions} not found. Write your own questions (format: docs/evaluating_generation.md) "
                 f"or try data/eval/demo_generation_questions.jsonl with --sections data/demo/sections.jsonl --model hash")
    answerable = load_answerable(args.questions) if args.questions else []
    out_of_scope = load_out_of_scope(args.oos) if args.oos and Path(args.oos).exists() else []
    index = index_from_args(args)

    if args.dry_run:
        chars = 0
        for q in answerable + out_of_scope:
            secs = retrieve(index, q["query"], args.mode, args.context_sections, args.n_chunks, args.rrf_k)
            chars += sum(len(m["content"]) for m in build_messages(q["query"], secs))
        print(f"{len(answerable)} answerable + {len(out_of_scope)} out-of-scope questions, "
              f"about {chars:,} prompt characters would be sent to the LLM endpoint "
              f"({os.environ.get('LLM_BASE_URL') or 'https://api.deepseek.com'}). Nothing was sent.")
        return

    model_tag = f"{os.environ.get('LLM_BASE_URL', '')}|{os.environ.get('LLM_MODEL', '')}"
    ask = make_ask(AnswerCache(args.cache or None), model_tag=model_tag)
    try:
        result = evaluate_generation(index, answerable, out_of_scope, ask, args.mode,
                                     args.context_sections, args.n_chunks, args.rrf_k)
    except RuntimeError as e:          # no API key
        sys.exit(str(e))
    print(f"LLM calls: {ask.stats['calls']}, answered from cache: {ask.stats['cached']}")
    _print_report(result)

    if args.out:
        result["config"] = {k: v for k, v in vars(args).items() if k not in ("out", "dry_run")}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
