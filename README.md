# german-grammar-rag

English | [简体中文](README.zh-CN.md)

Question answering over a Chinese-language German grammar textbook (70-page PDF, 52 numbered sections), with a
small, honest evaluation harness. Ask in Chinese, e.g. *"dem 什么时候用?"*, and get the relevant sections with
page numbers and a cited answer.

**Status: work in progress.** The pipeline, tests, a demo corpus, a 98-question evaluation set and experiments
E1, E2 and E4 are done (see [Results](#results)). E3 is **not done yet**, and the evaluation of the generated answers has a harness
([docs/evaluating_generation.md](docs/evaluating_generation.md), in Chinese) but no results on the real textbook. No number in this README is a measured result unless it is in the results table.

## Why this is more than "chat with a PDF"

- **Structure-aware parsing.** The PDF has a hidden anchor at the start of each section; sections are cut there,
  not by guessing. Different PDF extractors disagree about this file (one misplaces the anchors, another emits
  look-alike radical characters instead of normal Chinese characters), so the extractor choice is documented
  in [docs/decisions.md](docs/decisions.md).
- **Two units on purpose.** The *evaluation* unit is a section (gold label = section id such as `6.3`), the
  *retrieval* unit is a sub-chunk (embedding models truncate long input; one section is up to ~9,000 characters).
  Sub-chunk scores are merged back to sections.
- **Mixed Chinese/German tokenizer.** Chinese is segmented with jieba; German words keep their umlauts and ß
  (a plain `[A-Za-z]` pattern turns `Abhängigkeiten` into `Abh` + `ngigkeiten`).
- **Grammar words are content.** In a grammar book `der/die/das/dem/den/des` and prepositions like `mit/nach/bei`
  are what users ask about, so stopword removal is off by default and is tested as an experiment (E2).
- **Evaluation with uncertainty.** Hit@k and MRR on a labelled question set, each with a 95% bootstrap interval
  and the number of questions, plus paired comparisons between systems.

## Pipeline

```
PDF ─① parse_pdf─▶ sections ─② chunking─▶ sub-chunks ─④ index─▶ BM25 + dense vectors
question ─⑤ retrieve (BM25 / dense / hybrid-RRF)─▶ top sections ─⑥ generate (LLM, cited)─▶ answer
questions.jsonl ─⑧ evaluate─▶ hit@k, MRR, 95% CI
questions + key points ─⑨ evaluate_generation─▶ key-point coverage, citations, refusal rate
```

## Quickstart (no textbook needed)

```bash
pip install -r requirements.txt
pytest                                           # 40 tests
python src/cli.py "mit 后面要接什么格?" --sections data/demo/sections.jsonl --model hash
python src/evaluate.py --sections data/demo/sections.jsonl --questions data/eval/demo_questions.jsonl \
       --mode hybrid --model hash
```

`--model hash` is an offline stand-in for an embedding model so the demo runs without downloads.
`data/demo/` is a six-section corpus written for this repository; it is far too small to say anything
about retrieval quality, it only checks that the pipeline runs.

## Using your own copy of the textbook

The textbook is not distributed with this repository and must not be committed (`.gitignore` blocks
`data/raw/`, `data/sections.jsonl` and `data/index/`).

```bash
conda install -c conda-forge poppler               # provides pdftotext
python src/parse_pdf.py data/raw/<your-file>.pdf data/sections.jsonl
python src/cli.py "dem 什么时候用"                  # downloads BAAI/bge-m3 on first use
```

`parse_pdf.py` contains patterns specific to the PDF it was written for (hidden `@@x.y@@` anchors, running
header/footer). Another document needs its own parser.

Answers need an OpenAI-compatible endpoint: set `LLM_API_KEY` (and optionally `LLM_BASE_URL`, `LLM_MODEL`;
the defaults are `https://api.deepseek.com` and `deepseek-chat`). The prompt tells the model to answer only from the
retrieved sections and to cite them as `[6.3]`; the CLI then warns if it cites a section that was not retrieved.
Without a key the CLI prints the retrieved sections only.

## Evaluation protocol

The 98 questions are in `data/eval/`. They were **drafted with an LLM**, not written by the author (50 longer questions,
then 48 short, colloquial ones; 10 of the 50 deliberately reuse section-title wording). Each question is labelled with the
section(s) that answer it. The labels were checked against the textbook text by an LLM, which corrected 15 of them; the author has
not yet reviewed them all. Each line carries `author` and `gold_check` fields that say this. Questions written by the author
will be added with `author: mine` (see [docs/writing_questions.md](docs/writing_questions.md)). Experiments, each changing one variable:

| | Compared | Question | Status |
|---|---|---|---|
| E1 | BM25 / dense / hybrid | Does hybrid help? | done |
| E2 | grammar words kept / removed as stopwords | Does standard stopword removal hurt? | done (BM25 only) |
| E3 | questions copying section titles / natural questions | Does keyword search profit from title wording? | not done |
| E4 | sub-chunk size (300 / 500 / 800), cross-encoder reranking | Sensitivity | done |

### Evaluating the generated answers

`src/evaluate_generation.py` checks what the LLM does with the retrieved sections, with no judge model:

- **Answerable questions:** share of hand-written key points that appear in the answer, whether a gold section is cited,
  whether the citations are valid, and how often the model wrongly refuses.
- **Out-of-scope questions** (`data/eval/oos_questions.jsonl`): the textbook has no answer, so the model should say so.
  Reported: refusal rate, and how often it answers with a citation anyway.

```bash
python src/evaluate_generation.py --dry-run                      # builds the prompts, calls nothing
python src/evaluate_generation.py --out results/generation.json  # needs LLM_API_KEY
```

Answers are cached under `data/cache/` (git-ignored) and network errors and rate limits are retried. The results file
contains ids and scores only, no answer text. Details and limits: [docs/evaluating_generation.md](docs/evaluating_generation.md).

## Results

98 questions on the real textbook (40 natural, 48 short, 10 title-style), 500-character sub-chunks with 80
overlap, `BAAI/bge-m3` for the dense part, hybrid = BM25 + dense fused with RRF (k = 60). Intervals are 95%
bootstrap intervals over questions. Per-question results are in `results/`.

| System | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| E1 – BM25 | 0.765 [0.684, 0.847] | 0.929 [0.867, 0.969] | 0.990 [0.969, 1.000] | 0.852 [0.795, 0.902] |
| E1 – dense | 0.765 [0.684, 0.847] | 0.918 [0.857, 0.969] | 0.959 [0.918, 0.990] | 0.846 [0.785, 0.898] |
| E1 – hybrid | 0.878 [0.806, 0.939] | 0.959 [0.918, 0.990] | 0.980 [0.949, 1.000] | 0.917 [0.867, 0.958] |
| E2 – BM25, stopwords removed | 0.725 [0.633, 0.806] | 0.847 [0.775, 0.918] | 0.898 [0.837, 0.949] | 0.793 [0.723, 0.858] |

Reading the table (paired differences over the same 98 questions, 95% interval in brackets):

- **E1.** Hybrid beats BM25 on hit@1 by 0.112 (0.031 to 0.204) and beats dense by 0.112 (0.051 to 0.173); on MRR the
  differences are 0.065 (0.009 to 0.123) and 0.071 (0.037 to 0.106). Dense and BM25 are not distinguishable here
  (hit@1 difference 0.000, interval −0.102 to 0.102). At hit@5 all three are close, and BM25 is nominally the highest.
- **E2.** Removing stopwords lowers BM25 hit@1 by 0.041 (interval −0.020 to 0.112, includes 0) and MRR by 0.059
  (0.010 to 0.114). The evidence that it hurts is weak and only clear for MRR. The drop is concentrated in the short
  questions (hit@1 0.667 → 0.562) and absent in the longer ones (0.850 → 0.875); only 48 and 40 questions, no intervals computed.
- **By question type (hit@1, no intervals, small groups).**

  | | n | BM25 | dense | hybrid |
  |---|---|---|---|---|
  | natural (long) | 40 | 0.850 | 0.850 | 0.975 |
  | short | 48 | 0.667 | 0.646 | 0.771 |
  | title-style | 10 | 0.900 | 1.000 | 1.000 |

  Short questions are clearly harder. This is a difference between question sets, not an experiment on title wording (E3).
- **Misses.** Hybrid ranks a correct section first for 86 of 98 questions. It misses the top 5 for 2 questions, both short
  (*"für 后面是几格"*, *"aufmachen 在完成时里 ge 放哪里"*). Eleven of the 12 questions where it does not rank a correct section
  first are short questions; they tend to be confusable neighbouring sections (for example 5.4 behind 5.6, 8.4 behind 8.3).

### E4: chunk size and reranking

Hybrid retrieval on the same 98 questions, overlap fixed at 80 characters, differences paired against the
500-character baseline (95% interval in brackets). Reranking: `BAAI/bge-reranker-v2-m3` re-scores the top 20 chunks.

| Config | chunks | hit@1 | hit@3 | MRR | Δ hit@1 | Δ MRR |
|---|---|---|---|---|---|---|
| size-300 | 387 | 0.857 [0.786, 0.918] | 0.959 [0.918, 0.990] | 0.907 [0.857, 0.951] | −0.020 [−0.082, +0.041] | −0.011 [−0.046, +0.025] |
| size-500 (baseline) | 211 | 0.878 [0.806, 0.939] | 0.959 [0.918, 0.990] | 0.917 [0.867, 0.958] | – | – |
| size-800 | 135 | 0.847 [0.775, 0.908] | 0.949 [0.908, 0.990] | 0.903 [0.853, 0.945] | −0.031 [−0.082, +0.020] | −0.014 [−0.045, +0.013] |
| rerank (500, top 20) | 211 | 0.847 [0.775, 0.908] | 0.969 [0.929, 1.000] | 0.906 [0.858, 0.946] | −0.031 [−0.092, +0.031] | −0.011 [−0.056, +0.034] |

- **Chunk size.** No clear effect between 300 and 800 characters: every interval includes 0. 500 characters is nominally
  best, but it is not distinguishable from the other two on these questions.
- **Reranking.** It did not help here. hit@1 and MRR are nominally lower than the baseline (intervals include 0), hit@3 is
  nominally higher (0.969 against 0.959, also within noise). The only visible movement is hit@1 on the 40 natural questions
  (0.975 to 0.900, three questions), too small a group to conclude anything.
- This does not show that reranking is useless in general: it is one model, one setting (top 20) and one small question set
  where hybrid retrieval only has 12 first-place errors to fix.

The question files are in `data/eval/`, but the textbook text is not in this repository, so these numbers can only be
re-run with your own copy of the book.

## Limitations

- Single textbook, 52 sections: retrieval may be too easy to separate methods; distractor documents are planned.
- The question set is small, drafted by an LLM, and its labels were checked by an LLM rather than by a person, so some labels may still be wrong; intervals are wide.
- Colour coding in the PDF (e.g. case colours) is not used.
- The LLM answers have an evaluation harness but no results on the real textbook yet. The citation check only verifies
  that a cited section was retrieved, not that it supports the claim.
- E2 was only run with BM25. E4 tried one reranker with one setting, and its differences are all within noise.

## Layout

```
src/        parse_pdf · chunking · tokenize_zh_de · index · retrieve · generate · evaluate · evaluate_generation · cli · pipeline
tests/      40 tests (parsing, chunking, tokenizer, retrieval, metrics, generation, generation evaluation)
data/demo/  demo corpus written for this repo      data/eval/  question sets
docs/       decisions.md (design log) · writing_questions.md · evaluating_generation.md
results/    experiment outputs (section ids and metrics only, no textbook text)
```
