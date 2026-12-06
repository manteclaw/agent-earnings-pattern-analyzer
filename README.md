# agent-earnings-pattern-analyzer

A bring-your-own-log analyzer for per-task agent earnings logs. Point it at a JSONL log of task outcomes and it breaks earnings down by model, task type, and hour; measures recent earnings velocity; and scores a prospective model + task-type pairing by its historical success rate.

No network calls, no state files, no hardcoded paths — output goes to stdout only (plus an optional `--json` mode on `analyze` and `velocity`).

## Log format

One JSON object per line (JSONL):

| Field | Type | Required | Notes |
|---|---|---|---|
| `timestamp` | string | yes | ISO 8601, e.g. `2026-01-15T08:05:00Z` |
| `model` | string | yes | Model identifier, e.g. `model-a` |
| `task_type` | string | yes | Task category, e.g. `research`. Legacy key `type` is accepted as an alias. |
| `success` | bool | no | If absent, success is inferred from `reward > 0`. |
| `reward` | number | yes | Amount earned for the task, in whatever unit you log. Legacy key `amount` is accepted as an alias. |

Malformed lines are skipped and counted; the skipped count is reported. See `example-log.jsonl` for 24 fictional example entries using generic model names (`model-a`, `model-b`, `model-c`) and task types (`research`, `code-review`, `summarization`).

## Usage

The log path can be given as a positional argument, with `--log PATH`, or via the `EARNINGS_LOG` environment variable. There is no default path. Amounts are labelled with `--unit LABEL` (default: `credits`) — the tool is unit-agnostic.

```bash
export EARNINGS_LOG=example-log.jsonl
```

### `analyze` (default subcommand)

Breakdowns by model, task type, and hour, each with totals, task counts, and success rates.

```bash
python3 agent-earnings-pattern-analyzer.py example-log.jsonl analyze
python3 agent-earnings-pattern-analyzer.py example-log.jsonl            # same thing
python3 agent-earnings-pattern-analyzer.py example-log.jsonl analyze --unit USD --json
```

### `velocity`

Trailing-window earnings per hour. The window is anchored to the **latest entry's timestamp in the log**, not to wall-clock now, so results are reproducible on static logs.

```bash
python3 agent-earnings-pattern-analyzer.py example-log.jsonl velocity
python3 agent-earnings-pattern-analyzer.py example-log.jsonl velocity --window-hours 3 --json
```

`--window-hours` defaults to 6. Only successful entries with a positive reward count toward velocity.

### `score`

A 0–100 expected-payout score for one model + task-type pairing, with the sample sizes behind it always printed.

```bash
python3 agent-earnings-pattern-analyzer.py example-log.jsonl score --model model-a --task-type research
```

Scoring: `score = model success rate × 0.4 + task-type success rate × 0.6`, plus a +10 bonus when the combined average success reward for that model and task type is above 50, clamped to 0–100. An unknown model or task type contributes a neutral 50 baseline for its rate.

## Honest framing

- This is a bring-your-own-log tool. It was generalised from one operator's per-task platform log (the worked example it was built against was a Litcoiin earnings log) and has no built-in data source — it only knows what your log contains.
- The predictor is a simple historical-rate heuristic, not a model. It is only as good as the log volume behind it: small samples produce confident-looking nonsense. That is why `score` always prints the sample sizes behind the rates — treat a score built on a handful of entries as a guess, not a forecast.
- Velocity is a trailing average over the chosen window. A quiet window and a stalled pipeline look the same in this output.

## Tests

```bash
python3 -m pytest test_agent_earnings_pattern_analyzer.py
# or
python3 -m unittest test_agent_earnings_pattern_analyzer -v
```

## License

MIT — see `LICENSE`.
