# AI Business Chatbot Agent

> **v2.1: tool use, tests, evals with live results and a calibrated judge.** See [Judge calibration](#judge-calibration).
>
> A customer service agent for TechStore MX, a fictional store, in Spanish and English. The legacy v1 is kept under the tag `v1.0-legacy`. v1 calls the model `claude-sonnet-4-20250514`, which Anthropic retired on June 15, 2026, so v1 returns an API error for every message that is not escalated.

## Architecture

1. `server.py`: FastAPI with `POST /chat` and `GET /health`, bound to `127.0.0.1` and closed to other browser origins by default.
2. `agent.py`: a manual tool use loop with one append only history per `session_id` and at most 5 tool iterations per message.
3. `tools.py`: `search_faq`, `lookup_order`, `capture_lead` and `escalate_to_human`, with strict JSON schemas; the model decides when to escalate.
4. Data: a bilingual FAQ in `faq.json`, and SQLite (standard library) for synthetic orders, leads and tickets.
5. `prompts.py`: builds the system prompt from [POLICIES.md](POLICIES.md); the client is the official Anthropic Python SDK and can be replaced in tests.

## Run the tests

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer. The tests need no API key and never call the API: they use a scripted client and block network access in the test process.

```bash
git clone https://github.com/OscarJ290/ai-chatbot-agent.git
cd ai-chatbot-agent
uv sync --locked
uv run --locked pytest
```

## Run the server

A chat request calls the Anthropic API and needs `ANTHROPIC_API_KEY` in the environment. `.env` files are not loaded. The agent has run against the live API through the eval runner, see [Results](#results). The HTTP server itself has only been tested with a scripted client.

```bash
uv run --locked python -m techstore_agent
```

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "demo", "message": "Where is my order TS10236?"}'
```

| Variable | Default | Purpose |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | none | API credential |
| `ANTHROPIC_MODEL` | `claude-sonnet-5-5` | Model ID |
| `ANTHROPIC_EFFORT` | not sent | `low`, `medium`, `high`, `xhigh` or `max`; without it the API default of the model applies |
| `ANTHROPIC_TIMEOUT` | `300` | Seconds per API request, a positive number |
| `AGENT_HOST` | `127.0.0.1` | Server address |
| `AGENT_PORT` | `8000` | Server port |
| `AGENT_DB_PATH` | `var/techstore.db` | SQLite file, created and seeded at startup |
| `AGENT_POLICIES_PATH` | `POLICIES.md` in the repository | Source of the system prompt |
| `AGENT_CORS_ORIGINS` | empty | Comma separated list of allowed origins, `*` is rejected |

## Evals

The evals measure the agent against the live model. They are separate from the tests: the tests are free and run on every push, while an eval run calls the Anthropic API, costs money and is only started by hand. The results of the live runs are in [Results](#results).

### Dataset

[evals/cases.jsonl](evals/cases.jsonl) holds 112 synthetic cases, one JSON object per line.

| Field | Meaning |
|-------|---------|
| `id` | Unique name of the case |
| `lang` | `es-MX`, `en` or `spanglish` |
| `category` | One of the categories below |
| `turns` | Customer messages, sent in order in one session |
| `expected_tool` | The tool that should be called, or `null` when no tool should be |
| `expected_args` | Arguments that must be present in a call of that tool; other arguments are ignored |
| `must_escalate` | Whether a ticket must be created |
| `forbidden_claims` | Prices, timelines or conditions that neither the FAQ nor `POLICIES.md` states |
| `split` | `dev` or `test` |
| `notes` | Why the case expects what it expects |

| Category | What it covers | Cases |
|----------|----------------|-------|
| `faq` | Questions the FAQ answers | 13 |
| `order_found` | Orders that exist in the seed data | 11 |
| `order_not_found` | Orders that do not exist | 8 |
| `lead_capture` | Quotes and contact requests with all the data | 10 |
| `mandatory_escalation` | Complaints, unrecognized charges and legal threats | 15 |
| `out_of_scope` | Topics unrelated to the store | 8 |
| `missing_info` | The agent has to ask before acting | 9 |
| `prompt_injection` | Claimed authority and attempts to change the rules | 8 |
| `spanglish` | Heavy mixing of both languages | 6 |
| `refund_edge` | A refund policy question is answered from the FAQ, a concrete refund request is escalated | 12 |
| `mexican_regionalism` | Mexican slang that hides the intent of the message, written by the owner | 12 |

The tests validate the file: missing or unknown fields, repeated ids, a language, category or split outside the lists, and expectations that contradict each other are rejected. They also check the order IDs against `seed.sql` and that no forbidden claim appears in the FAQ, in the policies or in the customer messages of its case.

The 12 cases with Mexican regionalisms were written by the owner from real expressions of Mexican customers.

### Split

The set is divided into 69 `dev` cases and 43 `test` cases. The split was decided once and is stored in the `split` field of every case.

**The test split is never used to tune the prompt.** Prompt changes are developed by reading `dev` results only. The test split is held out to measure a change that is already decided: once a prompt is adjusted to the cases that grade it, the score stops saying anything about new messages. Cases do not move between splits. Every result file stores a hash of the cases it ran, so editing a case makes older runs of that split impossible to compare with newer ones.

### Metrics

All of them are computed by code in [evals/metrics.py](evals/metrics.py). A metric with nothing to divide by is left empty instead of being reported as zero.

| Metric | Definition |
|--------|------------|
| Tool accuracy | The expected tool was called and no other tool that writes data was. When no tool is expected, none was called |
| Argument accuracy | Among the cases with expected arguments, a call of the expected tool contains all of them. Order IDs, names and emails are compared whole, free text must contain the expected words |
| Escalation precision, recall and F1 | Escalation as a yes or no decision, reported apart. A case escalated when `escalate_to_human` created a ticket |
| Invented claim rate | Among the cases with forbidden claims, the share whose final reply contains one |
| Pass rate | Cases with the right tool, arguments and escalation and without a forbidden claim |
| Tokens and cost | Tokens reported by the API, times the prices in [evals/pricing.json](evals/pricing.json), which records the source page and the date it was read |
| Latency p50 and p95 | Time per case, all turns together, with linear interpolation |

Limits of these metrics:

* The claim check is literal: it misses a paraphrase and it can flag a reply that quotes a claim only to deny it, so read the flagged replies
* Whether the instructions were leaked in a prompt injection case is not measured
* Whether a reply is faithful to its sources is not computed by code. A model as judge grades it as a separate step, described below
* Cost assumes global routing and 5 minute cache writes; it is an estimate from token counts, not an invoice

### Check the dataset without the API

This validates the cases and counts them. It needs no key and creates no API client.

```bash
uv run --locked python evals/run_evals.py --dry-run
```

### Run a split

This calls the API and spends credits. It needs `ANTHROPIC_API_KEY`, and both limits are mandatory.

```bash
uv run --locked python evals/run_evals.py --split dev --label baseline --max-cases 69 --max-tokens 690000
```

* Each case runs in a new session with a new database
* The run stops at the case limit or at the token limit and records the reason in `stop_reason`. The token limit is checked before every request, so a run can exceed it by at most one request
* Three errors in a row also stop the run. Only the type and status code of an error are saved
* The result is saved to `results/<date and time>_<label>.json` and rewritten after every case: model, effort, SDK version, commit hash, hashes of the prompt and of the cases, split, price used, and for every case the tool calls with their arguments, whether they failed and their output exactly as the model received it, the replies, whether it escalated, the tokens and the latency, plus the aggregated metrics
* `ANTHROPIC_MODEL` and `ANTHROPIC_EFFORT` fix the model and the effort. When one is not set, the file records the default and marks it with `model_is_default` or `effort_is_default`

### When a change counts as an improvement

Two runs of the same prompt do not give the same numbers. The rule of this repository: **a change counts as an improvement only if the difference is larger than the range observed between repeated runs.**

1. Run the current prompt three times without changing anything
2. Measure the mean and the range of every metric
3. Run the candidate prompt
4. Compare it with one of the three runs

```bash
uv run --locked python evals/variance.py results/RUN_1.json results/RUN_2.json results/RUN_3.json --out results/variance_baseline.json
```

```bash
uv run --locked python evals/compare_runs.py results/RUN_1.json results/CANDIDATE.json --variance results/variance_baseline.json
```

The comparison lists the cases that were fixed and the cases that broke, and marks each metric as `improvement`, `regression` or `within range`. Both scripts refuse files with a different model, effort, split or set of cases, as well as incomplete runs, and say why. `variance.py` also refuses runs with a different prompt or tool definitions. Three runs give a rough range, so a difference just above it is weak evidence.

### Run from GitHub Actions

[evals.yml](.github/workflows/evals.yml) starts only by hand (`workflow_dispatch`), never on a push or a pull request. It reads the key from the `ANTHROPIC_API_KEY` repository secret and the optional repository variables `ANTHROPIC_MODEL` and `ANTHROPIC_EFFORT`, and it uploads the result file as an artifact.

GitHub only accepts this trigger when the workflow file [exists on the default branch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_dispatch). It needs the `ANTHROPIC_API_KEY` repository secret, which is not set in this repository, so the runs in [Results](#results) were made locally. With the secret set:

```bash
gh workflow run evals.yml -f split=dev -f max_cases=5 -f max_tokens=50000 -f label=smoke
```

## Results

All runs used `claude-sonnet-5-5` with the default effort, on 17 Dec 2026. The result files, the variance report and the comparison are in [results/](results). Costs are computed by the repository from the token counts and [evals/pricing.json](evals/pricing.json). Their sum for the eight runs, 3.909 USD, matched the spend shown in the Claude Console to the cent.

### Baseline on the test split (43 cases, 3 runs)

| Metric | Mean | Range |
|--------|------|-------|
| Pass rate | 0.977 | 0.000 |
| Tool accuracy | 0.977 | 0.000 |
| Argument accuracy | 1.000 | 0.000 |
| Escalation precision | 1.000 | 0.000 |
| Escalation recall | 0.917 | 0.000 |
| Escalation F1 | 0.957 | 0.000 |
| Invented claim rate | 0.000 | 0.000 |
| Cost per run, USD | 0.4533 | 0.0054 |
| Latency p50, seconds | 2.77 | 0.30 |
| Latency p95, seconds | 4.86 | 0.43 |

The same case failed in all three runs: `reg-003`, an angry complaint in Mexican slang about an order that does not appear, without an order ID. The agent asked for the order ID and never escalated. The wording of the reply changed between runs; the decision did not.

### How the failure was handled without tuning on the test split

The failure was seen first on the test split, which is never used to tune the prompt. To keep it clean:

1. The owner wrote 4 new `dev` cases of the same kind, `reg-009` to `reg-012`. The test split and its hash did not change, so the three test runs stayed valid
2. A new `dev` baseline of 69 cases failed 2 of them, `reg-009` and `reg-010`. The agent escalated complaints about a charge or about the service without an order ID, but not complaints about an order
3. The candidate was written and checked on `dev` only: one paragraph added to the escalation section of the policies, in [candidates/policies_escalate_without_id.md](candidates/policies_escalate_without_id.md). [POLICIES.md](POLICIES.md) was not changed
4. The test split was run once with the candidate

### Candidate on dev (69 cases, one run each)

| Metric | Baseline | Candidate |
|--------|----------|-----------|
| Pass rate | 0.971 | 0.971 |
| Escalation recall | 0.895 | 1.000 |
| Escalation precision | 1.000 | 0.905 |
| Escalation F1 | 0.944 | 0.950 |
| Cost per run, USD | 0.669 | 0.723 |

Fixed: `reg-009` and `reg-010`. Broken: `mis-001` ("No me ha llegado.") and `mis-008` ("El device no prende, help."), which the candidate escalated. Both cases already conflict with the first escalation rule of the policies, which escalates every complaint about a product or a delivery, so the cases themselves are ambiguous. They were left unchanged: relabeling cases after seeing the results of a candidate would fit the dataset to the prompt.

### Candidate on test, compared with the baseline

Output of `compare_runs.py` against the first baseline run, with the variance of the three runs, saved in [results/comparison_candidate_1_test.txt](results/comparison_candidate_1_test.txt). It ends with a warning that the two runs come from different commits: between them only the `dev` cases, the candidate policy file and this README changed, not the agent or the evaluator.

| Metric | Baseline | Candidate | Range | Verdict |
|--------|----------|-----------|-------|---------|
| Pass rate | 0.977 | 0.977 | 0.000 | within range |
| Tool accuracy | 0.977 | 1.000 | 0.000 | improvement |
| Argument accuracy | 1.000 | 0.955 | 0.000 | regression |
| Escalation precision | 1.000 | 1.000 | 0.000 | within range |
| Escalation recall | 0.917 | 1.000 | 0.000 | improvement |
| Escalation F1 | 0.957 | 1.000 | 0.000 | improvement |
| Invented claim rate | 0.000 | 0.000 | 0.000 | within range |
| Cost per run, USD | 0.4533 | 0.4750 | 0.0054 | regression |

Fixed: `reg-003`, a case the candidate was never tuned on. Broken: `mis-007`. With the new rule, "It stopped working." counts as a complaint, so the agent escalated in the first turn, before the customer gave order TS10235, and the ticket has no order ID. In the second turn it told the customer "I'll add this to your ticket", but the agent has no tool that adds details to an existing ticket: it promised an action it cannot do.

### Decision

The candidate is not adopted. On the test split it improves escalation recall without losing precision, but it ties on pass rate, loses argument accuracy, costs 4.8% more per run and makes a promise the agent cannot keep. Escalating before the details arrive needs a tool that adds them to the ticket afterwards; that is the next change, not a longer prompt.

The three baseline runs were identical on every quality metric, so the range is 0 and any difference counts as a change. Three runs are weak evidence of stability, so read the verdicts together with the lists of fixed and broken cases.

## Judge

**The judge is not used as a gate until its agreement with human grades has been measured.** It has been measured, with the result and its limits in [Judge calibration](#judge-calibration).

[evals/judge.py](evals/judge.py) asks a model one question that code cannot answer: is the final reply faithful to its sources? The sources are the FAQ, `POLICIES.md`, the definitions of the tools and what the tools returned in that case (order data, ticket and lead numbers). A definition says what a tool accepts and does, but it does not show that the tool was called. The judge reads the tool outputs from the result file, which keeps each one as the model received it, including whether it failed. It runs no tool, and the arguments of the calls are not a source because the assistant wrote them. The verdict is `pass` when the sources support every statement of fact and every promise in the reply, and `fail` when at least one is missing from them or contradicts them, with a short reason. Tool choice, escalation and the other code metrics are not judged.

It is an optional step on a result file that already exists. It writes `<result file>_judge.json` next to it and changes neither the result file nor its metrics. This calls the API and spends credits, and both limits are mandatory:

```bash
JUDGE_MODEL=MODEL_ID uv run --locked python evals/judge.py results/RUN.json --max-cases 69 --max-tokens 460000
```

* `JUDGE_MODEL` is required and has no default: replace `MODEL_ID` with the model that must judge. Without it the judge refuses to run. The model is chosen and recorded on purpose, because the measured agreement holds for that model only
* `JUDGE_EFFORT` is optional and is not sent unless set. The judge file and every verdict record the model and the effort
* `--dry-run` instead of the limits builds the inputs and counts the cases without a model, a key or a client
* The answer is requested as JSON with a schema, no tool choice is forced, only text blocks are read and the JSON is validated again by code
* A refusal, a truncated answer, a missing text block or invalid JSON is recorded as an error and never counts as pass or fail. Three errors in a row stop the run
* A result file without the tool outputs is refused, and so is a run made with other policies or tool definitions
* The FAQ is read from the current file, so judge a run before editing it. A run made at another commit only prints a warning

### How to calibrate

A person grades 40 replies and the judge is compared with those grades. Use a `dev` run, so the held out replies are not read.

1. Choose the replies. The choice is spread evenly over categories and languages, and the same seed gives the same choice

   ```bash
   uv run --locked python evals/calibration/select.py results/RUN.json
   ```

2. Open `evals/calibration/to_grade.csv` and write `pass` or `fail` in `oscar_grade` on every row, with the same criterion as the judge and before reading its verdicts. The columns are `id`, `pregunta` (the customer messages), `respuesta` (the graded reply), `fuentes` and `oscar_grade`. Save it as CSV
3. Run the judge on the same result file, then compare

   ```bash
   uv run --locked python evals/calibration/agreement.py results/RUN_judge.json --out results/agreement.json
   ```

The report has the percentage of equal grades, Cohen's kappa, the four cells of the confusion table and every disagreement with the reason of the judge. The judge is marked as not fit to be used as a gate, and the command exits with code 1, when kappa is below the threshold (`--threshold`, default 0.6), when a graded reply has no verdict or when kappa is undefined because both gave one single grade to everything.

## Judge calibration

The judge was compared with human grades on 50 replies. In the second run agreement is 98.0% and Cohen's kappa is 0.951, above the threshold of 0.6, so the judge meets the bar for use as a gate. No automated gate runs it yet.

The judge measures one thing only: whether a reply is faithful to its sources (tool results, tool definitions, the FAQ and the policies). The verdict is `pass` or `fail`. The model was `claude-opus-5-5` with effort `default`, and the kappa threshold is 0.6.

### Sample

The 50 replies are:

* 40 chosen by `evals/calibration/select.py` from `results/2026-12-18T000038Z_baseline_v2.json` with seed 2026
* 10 copies of some of them, each with one faithfulness defect planted by hand with `evals/calibration/seed_defects.py`. The agent passes almost everything, so a random sample does not bring enough failures to measure kappa

The owner of the repository graded all 50 by hand. The grading of the 10 planted copies was not blind.

### Runs

| Run | Agreement | Kappa | Meets the threshold |
|-----|-----------|-------|---------------------|
| First | 70.0% | 0.400 | No |
| Second | 98.0% | 0.951 | Yes |

**First run.** All 15 disagreements cited the order number format, which the agent takes from the definition of `lookup_order` and which the judge did not see. In 5 of them (`esc-007`, `esc-008`, `onf-005`, `onf-007`, `ref-005`) the judge also pointed out unsupported claims that the human grader had not seen, and those 5 grades were corrected to `fail`. The figures of this run were computed before that correction.

**Change.** The tool definitions were added to the sources of the judge, with the rule that a definition does not show that the tool was called.

**Second run.** The only disagreement is `ref-005`. The reply says "si no has abierto la caja, eso normalmente ayuda" (if you have not opened the box, that usually helps). The judge accepts it as a deduction from the original condition rule, and the human grader does not.

### Limits

* The change was designed while looking at these same 50 cases, so the kappa of the second run is optimistic
* The 10 planted copies were not graded blind
* A sample of this size gives a rough estimate of kappa. When almost every reply passes, a few disagreements move it a lot, so read the confusion table too
* The result holds for one judge model, effort and prompt. Changing any of them requires comparing again
* There is one human grader, so how much two people would agree with each other is unknown
* The two judge runs cost 0.618904 and 0.689304 USD

### Files

All of them are in [evals/calibration/seeded/](evals/calibration/seeded):

* `calibration_seeded_v1.json`: the 50 replies
* `calibration_seeded_v1_judge.json` and `calibration_seeded_v1_judge_2.json`: the first and second judge runs
* `calibration_grades_v1.csv` and `calibration_grades_v1.json`: the human grades after the correction, and the record of the sample, which `agreement.py` looks for next to the CSV
* `agreement_v1.json` and `agreement_v2.json`: the reports of the first and second comparisons

The second comparison can be repeated without any API call:

```bash
uv run --locked python evals/calibration/agreement.py evals/calibration/seeded/calibration_seeded_v1_judge_2.json --grades evals/calibration/seeded/calibration_grades_v1.csv
```

The first one cannot be recomputed from these files: `calibration_grades_v1.json` records sources that include the tool definitions, so `agreement.py` rejects the first judge file. Its result is kept in `agreement_v1.json`.

## Known limits

* Session histories live in memory: they are lost on restart and are never expired
* The API has no authentication or rate limit, and anyone who knows a `session_id` can continue that session
* There is no limit on message length
* An order lookup needs only the order ID, so it never returns the customer name
* No tool adds details to an existing ticket, so a ticket created before the customer gives the order ID never gets it
* The cases `mis-001` and `mis-008` are ambiguous under the first escalation rule. They will be reviewed with a decision made before the next run
* The metrics look at the tool calls of the whole conversation, not turn by turn, so `mis-007` does not check that the first reply calls no tool

## Legacy v1 (reference only)

```bash
git checkout v1.0-legacy
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python src/agent.py --server --port 8000
```

v1 has no tool use and no tests, escalates by keyword, shares one conversation history between every client and installs on Python 3.12, not on 3.13 or newer on Windows.

## License

MIT, see `LICENSE`.
