# credit-doc-lab

Personal research project: compare approaches for extracting structured loan terms from public
credit agreements. **Milestone 1** is a plain Gemini baseline (PDF + JSON schema in, JSON out) with
reproducible, offline-capable evaluation. A document-navigation agent comes later. This is a
prototype, not evidence of production reliability.

## Status and findings so far

* **Built (Milestone 1):** a baseline that sends the whole PDF plus the JSON schema to Gemini, an
  offline baseline scorer, a committed 6 dev / 4 holdout split, and saved per-run records.
* **Dev-split results:** not yet measured. Saved runs are git-ignored and none are committed, so no per-field outcomes, field pass rate (over 6 documents x 13
  fields = 78 field decisions) or token usage are reported. When added, they will come from the
  offline baseline scorer only, which approximates the LLM judge and is not comparable with the
  paper's numbers.
* **Context fit:** whether the whole document fits in context for these documents is not yet
  confirmed from dev-split runs (token usage not yet measured here). Until it is, there is no
  evidence that a page-range navigation agent is needed. That agent is planned, not built.
* **Not done:** the official scorer has not been run end to end; the holdout has not been run
  (no holdout results are reported); there are no citations; there is only one document type.
* **Error review:** [docs/error_review_dev.md](docs/error_review_dev.md) is a placeholder until
  dev-split runs exist.
* **Next steps:** review the misses, try harder or longer documents, then build the navigation
  agent only if scale forces it.

## Dataset

The data comes from the credit-agreement subset of
[ContextualAI/extract-bench](https://github.com/ContextualAI/extract-bench), pinned to commit
`ca81763…`:

| Need | Finding |
|---|---|
| Source PDFs | Yes: 10 credit agreements in `dataset/finance/credit_agreement/pdf+gold/` (~1–2 MB each; 97–218 pages, mean 137, 1,368 total). 4 more PDFs in `_extra/` have no reference answers and are skipped. |
| Schema | Yes: `credit_agreement-schema.json` (JSON Schema + per-field `evaluation_config`; 13 scored fields). |
| Reference answers | Yes: `*.gold.json`, described as human-validated. |
| Scoring | Yes: `extract_bench` Python package. Deterministic metrics, plus LLM-judged `string_semantic` / `array_llm` (via LiteLLM; default judge `vertex_ai/gemini-2.5-flash`). |
| License | Repo is MIT (© 2026 Contextual AI); the paper says dataset and framework are released under MIT. The paper also states the credit agreements are public-domain SEC EDGAR exhibits (the authors' statement; not independently verified). The dataset README itself just says "See the repository LICENSE". See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). |

The paper (Ferguson et al., arXiv:2602.12247) adds these details: the credit subset has 13 fields
(269 gold values over 10 documents), annotated by a three-person team in about 2.9 hours total,
with no inter-annotator agreement reported. Omission (gold has a value,
prediction empty) is deliberately separated from hallucination (gold null, prediction has
a value), which is how `missing` / `unexpected` are defined here. The paper does not mention these
quirks in the data: a few gold values are the literal string `"NOT_FOUND"` (the official
scorer treats it as ordinary text, and the schema never asks for it, so a model returning `null`
is marked wrong on those fields), and long text fields (`borrowing_request`, `use_of_proceeds`)
hold verbatim, often messy contract text.

`prepare` downloads these via the GitHub trees API + `raw.githubusercontent.com` at the pinned
commit and verifies each file's git blob SHA-1 against the tree listing. Data goes to
`data/credit_agreement/` (git-ignored); `pdfs/` and `reference/` are separate directories.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -e ".[dev]"                               # use ".[dev,official]" for the official scorer
cp .env.example .env                                  # optional: add a key if not already in the environment
```

After pulling dependency updates, rerun `pip install -e ".[dev]"` in the activated environment.

Extraction accepts `GOOGLE_API_KEY` or `GEMINI_API_KEY` from the environment or `.env`.
If both are nonempty, `GOOGLE_API_KEY` takes precedence, including when one is in `.env`
and the other is in the environment; setting only one is recommended. Empty values are ignored.
The optional official scorer's judge has separate credential requirements (see Evaluation).
`--help`, tests, `prepare`, `split`, baseline `evaluate`, and `report` work without an API key.

## Usage

```bash
credit-doc-lab prepare                      # download the subset (~18 MB)
# splits/credit_agreement.json is already committed; `split` regenerates it

credit-doc-lab extract --doc adbe_credit_agreement_2000_08_09 --model <gemini-model>
credit-doc-lab evaluate runs/<run-dir> --details
credit-doc-lab batch --split dev --model <gemini-model>    # 6 dev documents
credit-doc-lab evaluate                                    # all runs, baseline scorer
credit-doc-lab report --details --output runs/report.md
```

Other inputs: `extract --pdf my.pdf --schema my-schema.json`; score a bare prediction file with
`evaluate --prediction pred.json --doc <id>`. Model: `--model`, else the `CREDIT_DOC_LAB_MODEL`
environment variable, else `gemini-3.8-flash` (the name used in the official google-genai README;
not checked against the live model list, so pass `--model` explicitly).

`extract` and `batch` print progress to stderr, including the model, request attempts, retries,
validation and saving. While a document is being processed, an elapsed-time message appears every
15 seconds. This is a local heartbeat, not confirmation of server-side progress. The SDK timeout
setting defaults to 300 seconds; it is not necessarily a total wall-clock limit. Use `--timeout`
and `--max-retries` to adjust the settings.
Interrupting with Ctrl+C stops the local command but may not cancel a request already sent to Gemini.

### How extraction works

* The PDF is sent inline as `application/pdf` bytes via the `google-genai` SDK
  (`Part.from_bytes`), with `response_mime_type="application/json"` and `response_json_schema`.
* **Schema translation** (explicit, in `schema.py`): only the scorer-only `evaluation_config` keys
  are removed; everything else is passed through. Nothing checks Gemini's supported-schema subset,
  so an unsupported keyword would show up as an API 400.
* The output is parsed and validated against the JSON Schema (`jsonschema`); run records and
  evaluation results are Pydantic models. Bad JSON, schema violations and empty replies are saved as
  `invalid_output` runs, not discarded.
* Retries: transient failures (HTTP 5xx, 408, 429, network errors) retry up to `--max-retries`
  (default 3) with backoff; other errors fail immediately. Every failed attempt is recorded.
* Limitations: PDFs over 15 MiB are rejected (inline only; the Files API is not implemented).
  For this subset, the paper reports that Gemini 3 Flash and Pro
  ingested all ten PDFs (up to 218 pages) while Claude's 100-page limit rejected them. The API
  usage follows the google-genai SDK README and source.
* Reference answers never enter requests: `extract.py` has no reference parameter and imports no
  dataset/scoring code (enforced by `tests/test_reference_isolation.py`).

### Document size and practical limits

The baseline sends the entire PDF in one request. The ten prepared agreements are 97-218 pages and
approximately 1-2 MB each. As one measurement, a 97-page Adobe agreement run with
`gemini-3.8-flash` reported 50,533 input tokens (about 521 per page). Applying that rate to the
218-page agreement gives a rough estimate of 114,000 input tokens. This is an extrapolation from
one document, not a measured token count or a reliable conversion for arbitrary PDFs; layout,
content, model, and request configuration can affect usage. The run record's `token_usage` reports
actual usage when supplied by the API, including input, output, and thinking tokens.

Several different limits and failure modes matter:

* **Local file-size limit:** this project rejects PDF files over 15 MiB (15,728,640 bytes) before
  sending them. This is a byte limit, not a page or token limit; the Files API is not implemented.
* **Model and API limits:** Google's documentation lists an input limit of 1,048,576 tokens for
  [Gemini 3.8 Flash](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash) and up to
  1,000 PDF pages per request in its
  [document-processing guidance](https://ai.google.dev/gemini-api/docs/document-processing).
  The combined input must also fit the model's context window. Limits can change or differ for
  other models; check the current documentation.
* **Estimates are not limits:** at the Adobe run's rate, 1,000 pages would be roughly 521,000
  input tokens, while the input-token limit alone would correspond to roughly 2,000 pages.
  The latter is only arithmetic, not a supported PDF size: the documented page limit, this
  project's byte cap, or actual token usage could be reached first.
* **Practical reliability:** longer documents can increase latency, cost, timeout risk, and the
  difficulty of finding or correctly interpreting scattered terms, even when they fit all limits.
  Several hundred pages is a reasonable point to test carefully, not a measured failure threshold.
  Compare whole-document extraction against section selection or other approaches on representative
  documents. Schema-valid output does not establish factual accuracy; evaluate extracted values
  against reference answers or review them.

### Saved runs

Each run is `runs/<timestamp>_<doc>_<model>_<id>/run.json` with: document id/path/SHA-256, schema
hash (as loaded and as sent), model, SDK version, prompt version, config, start/end time, elapsed
seconds, token usage exactly as the API reported it (`null` if absent), finish reason, raw response
text and full response dump, parsed prediction, validation result, and errors. `evaluate` writes
`evaluation_<scorer>.json` into the same directory. Prices are not computed.

## Evaluation

Both scorers report per-field outcomes: **correct**, **incorrect**, **missing** (gold has a value,
prediction null/absent), **unexpected** (prediction has a value, gold is null/absent), and
**invalid** (wrong type, or no usable output, which scores every field 0).
`evaluate` lists every field and its outcome; add `--details` to show the full reference and
predicted values for each field. `report --details` instead summarizes non-correct fields.

* `--scorer baseline` (default): offline, deterministic, **not the official scorer**. It follows
  each field's `evaluation_config` but approximates the LLM-judged metrics with string similarity
  (threshold 0.8, as in the official `string_fuzzy`; short strings containing digits must match
  exactly; arrays are matched greedily and scored by recall). It under-credits paraphrases and can
  over-credit near-verbatim text; its numbers are not comparable with published ExtractBench results.
* `--scorer official`: wraps `extract_bench.ReportBuilder` (needs the `official` extra). It needs an
  LLM judge: default `gemini/gemini-2.5-flash` through LiteLLM using `GEMINI_API_KEY`
  (`--judge-model` to change). If any judge call fails the command errors instead of saving
  deflated scores. The judge-backed path has been exercised end to end with a live key; the saved
  official evaluations use `gemini-3.8-flash` as the judge.

### Actual-run findings

Seven documents have been extracted with `gemini-3.8-flash` and evaluated with the offline baseline
scorer. The runs use the v1 prompt and have one run per document. The baseline gives a mean field pass rate of **76.9%** and a mean field score of
**0.841** across those seven documents. These baseline numbers are not directly comparable with
published ExtractBench results or with the paper's `official` scores.

Six of the seven documents also have official ExtractBench evaluations:

| Document | Official pass rate | Official field score |
|---|---:|---:|
| Amazon | 92.3% | 0.892 |
| Boeing | 69.2% | 0.688 |
| Berkshire Hathaway | 100.0% | 1.000 |
| Cisco | 92.3% | 0.917 |
| Disney | 84.6% | 0.883 |
| Trimble | 100.0% | 0.989 |

Across those six documents, the official mean pass rate is **89.7%** and the mean field score is
**0.895** (70 of 78 field decisions passed). The best results were complete 13-of-13 passes for
Berkshire Hathaway and Trimble. Disney's two misses were both party-related: an omitted co-agent
and extraction of a lender list when the gold answer was `NOT_FOUND`. Boeing was the weakest result
at 9 of 13 fields, with three missing fields and one incorrect borrowing-request field.

The baseline and official results differ substantially for some documents. For example, Amazon
passes 61.5% of fields under the offline string-similarity scorer but 92.3% under the official
judge. In particular, the baseline wrongly rejects semantically equivalent legal text and
representations such as `"New York"` versus `"State of New York"`. This confirms that the baseline
is useful for repeatable development checks but should not be used as a substitute for official
evaluation.

No Adobe official evaluation is saved yet, and no holdout batch or confidence intervals are
reported. These are single-run development observations, not a benchmark comparison or evidence
of production reliability. The generated baseline report is at
[`runs/report.md`](runs/report.md); individual official evaluations are in their corresponding
`runs/<run>/evaluation_official.json` directories.

## Reference points from the paper (not comparable with our baseline scorer)

On the credit subset the paper reports field pass rates (fields passed over 130 = 10 documents x
13 fields; invalid output counts as 0), using Gemini 2.5 Flash as judge with pass threshold 0.7 and
a 0.8 Levenshtein threshold, single runs, default API parameters:

| Mode | Gemini 3 Flash | Gemini 3 Pro |
|---|---|---|
| Prompt mode (schema in a zero-shot prompt, Appendix D) | 111/130 (85.4%) | 110/130 (84.6%) |
| Provider structured-output mode (closest to this repo) | 83.8% | 88.5% |

These are quoted from the paper and are not results of this repo. Our baseline differs
(structured output with a system instruction, different prompt), and the offline baseline scorer
approximates the judge, so only `--scorer official` with the same judge is a fair comparison, and
even then single runs on 10 documents are noisy. The paper also finds structured-output mode lowers
validity on large schemas (not on this small one) and reports that models are unreliable on its
larger schemas; neither was tested here.

## Reserving documents for evaluation

`splits/credit_agreement.json` is a deterministic 6 dev / 4 holdout split (seed 0), committed so the
holdout cannot drift. Tune prompts, models and settings on **dev only**. Run the holdout once, at
the end, with the configuration frozen (`batch --split holdout --allow-holdout`), and report dev and
holdout separately. Do not use `split --force` after you have seen results. Any iteration driven by
holdout results turns it into a second dev set.

## Limitations of a small public benchmark

Ten documents (13 scored fields each; 130 field decisions per full pass) give very noisy estimates; differences of a few fields are not
meaningful, and no confidence intervals are computed. The documents are public and may appear in
model training data. Gold labels have quirks (above), were made by three annotators, and have no reported agreement statistic. There is one schema and one document type.
A cited quote or any other evidence being present would not prove a value is semantically correct;
this milestone has no citations anyway. Results here do not establish production reliability.

## Tests

```bash
pytest          # offline; model calls are mocked
```

Covers output validation, scoring outcomes, retry bounds, run records, offline evaluation/report,
split determinism, and reference isolation. `docs/example_report_SYNTHETIC.md` is a **synthetic**
format example (mocked model, made-up data), not a real result.
