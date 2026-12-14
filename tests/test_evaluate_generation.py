import json
import urllib.error
from pathlib import Path

import pytest

from chunking import build_chunks
from evaluate_generation import (AnswerCache, ask_with_retry, evaluate_generation, key_point_coverage,
                                 load_answerable, load_out_of_scope, make_ask)
from generate import REFUSAL, SYSTEM_PROMPT, is_refusal
from index import HashEmbedder, build_index, load_jsonl

ROOT = Path(__file__).resolve().parent.parent
SECTIONS = load_jsonl(ROOT / "data/demo/sections.jsonl")
ANSWERABLE = load_answerable(ROOT / "data/eval/demo_generation_questions.jsonl")
OOS = load_out_of_scope(ROOT / "data/eval/oos_questions.jsonl")


@pytest.fixture(scope="module")
def index():
    return build_index(build_chunks(SECTIONS, 500, 80), HashEmbedder())


def test_refusal_sentence_is_the_one_the_prompt_asks_for():
    assert REFUSAL in SYSTEM_PROMPT
    assert is_refusal(f"{REFUSAL}。") and not is_refusal("与格 [demo-2]")


def test_key_point_coverage_accepts_any_spelling_and_ignores_case():
    kps = [["与格", "Dativ"], ["aus", "bei"]]
    assert key_point_coverage("用 dativ,例如 BEI", kps) == 1.0
    assert key_point_coverage("用与格", kps) == 0.5
    assert key_point_coverage("不知道", kps) == 0.0


def test_loaders_reject_bad_rows(tmp_path):
    bad = tmp_path / "q.jsonl"
    bad.write_text('{"id": "x", "query": "q", "gold": ["1"], "key_points": []}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_answerable(bad)
    bad.write_text('{"id": "x", "query": "q", "gold": ["1"]}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_answerable(bad)
    bad.write_text('{"id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_out_of_scope(bad)


def test_plain_string_key_point_is_wrapped(tmp_path):
    p = tmp_path / "q.jsonl"
    p.write_text('{"id": "x", "query": "q", "gold": ["1"], "key_points": ["den"]}\n', encoding="utf-8")
    assert load_answerable(p)[0]["key_points"] == [["den"]]


def test_a_model_that_cites_the_gold_section_scores_well(index):
    def fake_ask(messages):
        return "答案是与格,aus bei nach seit von zu 都接与格 [demo-2]。"

    res = evaluate_generation(index, ANSWERABLE, [], fake_ask, mode="bm25")
    row = {r["id"]: r for r in res["answerable"]}["g01"]
    assert row["cited_gold"] and row["valid_citation"] and not row["refused"]
    assert row["key_point_coverage"] == 1.0
    assert res["metrics"]["answerable"]["wrong_refusal"]["mean"] == 0.0


def test_a_model_that_always_refuses_is_right_on_out_of_scope_and_wrong_on_answerable(index):
    res = evaluate_generation(index, ANSWERABLE, OOS, lambda m: REFUSAL, mode="hybrid")
    assert res["metrics"]["out_of_scope"]["refusal_rate"]["mean"] == 1.0
    assert res["metrics"]["out_of_scope"]["answered_with_citation"]["mean"] == 0.0
    assert res["metrics"]["answerable"]["wrong_refusal"]["mean"] == 1.0
    assert res["metrics"]["answerable"]["valid_citation"]["mean"] == 0.0


def test_invented_citation_is_not_valid(index):
    res = evaluate_generation(index, ANSWERABLE[:1], [], lambda m: "与格 [demo-2] [9.9]", mode="bm25")
    row = res["answerable"][0]
    assert row["invalid_citations"] == ["9.9"] and not row["valid_citation"]


def test_results_contain_no_answer_text(index):
    secret = "ANSWER-TEXT-THAT-MUST-NOT-LEAK"
    res = evaluate_generation(index, ANSWERABLE, OOS, lambda m: f"{secret} [demo-2]", mode="bm25")
    assert secret not in json.dumps(res, ensure_ascii=False)


def test_cache_avoids_a_second_call_and_survives_a_restart(tmp_path):
    path = tmp_path / "cache.jsonl"
    calls = []

    def fake_call(messages):
        calls.append(1)
        return "答案"

    msgs = [{"role": "user", "content": "q"}]
    ask = make_ask(AnswerCache(path), call=fake_call, model_tag="m")
    assert ask(msgs) == "答案" and ask(msgs) == "答案"
    assert len(calls) == 1 and ask.stats == {"calls": 1, "cached": 1}
    ask2 = make_ask(AnswerCache(path), call=fake_call, model_tag="m")     # new process
    assert ask2(msgs) == "答案" and len(calls) == 1
    ask3 = make_ask(AnswerCache(path), call=fake_call, model_tag="other-model")
    ask3(msgs)
    assert len(calls) == 2                                              # different model = different key


def _http_error(code):
    return urllib.error.HTTPError("https://x.test", code, "err", {}, None)


def test_retry_recovers_from_rate_limit_and_network_errors():
    outcomes = [_http_error(429), urllib.error.URLError("down"), "ok"]
    waits = []

    def flaky(messages):
        o = outcomes.pop(0)
        if isinstance(o, Exception):
            raise o
        return o

    assert ask_with_retry([], flaky, retries=3, wait=1.0, sleep=waits.append) == "ok"
    assert waits == [1.0, 2.0]                                          # waits grow


def test_retry_does_not_repeat_errors_that_cannot_fix_themselves():
    calls = []

    def bad_request(messages):
        calls.append(1)
        raise _http_error(400)

    with pytest.raises(urllib.error.HTTPError):
        ask_with_retry([], bad_request, sleep=lambda s: None)
    assert len(calls) == 1

    def no_key(messages):
        calls.append(1)
        raise RuntimeError("Set the LLM_API_KEY environment variable first.")

    with pytest.raises(RuntimeError):
        ask_with_retry([], no_key, sleep=lambda s: None)
    assert len(calls) == 2


def test_retry_gives_up_after_the_limit():
    calls = []

    def always_down(messages):
        calls.append(1)
        raise urllib.error.URLError("down")

    with pytest.raises(urllib.error.URLError):
        ask_with_retry([], always_down, retries=2, sleep=lambda s: None)
    assert len(calls) == 3
