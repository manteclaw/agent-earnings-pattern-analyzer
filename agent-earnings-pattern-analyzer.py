#!/usr/bin/env python3
"""Agent Earnings Pattern Analyzer.

Bring-your-own-log analyzer for per-task agent earnings logs (JSONL).

Subcommands:
  analyze   Breakdowns by model / task type / hour, with success rates.
  velocity  Trailing-window earnings per hour, anchored to the latest
            entry in the log (not wall-clock time).
  score     0-100 expected-payout score for a model + task type pair,
            based on historical success rates.

Log path resolution: positional argument, --log PATH, or the
EARNINGS_LOG environment variable. There is no default path.
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

SUBCOMMANDS = ("analyze", "velocity", "score")
NEUTRAL_BASELINE = 50.0
HIGH_REWARD_THRESHOLD = 50.0
HIGH_REWARD_BONUS = 10.0


def parse_timestamp(value):
    """Parse an ISO 8601 timestamp string; return an aware datetime or None."""
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def normalise_entry(raw):
    """Normalise one decoded JSON object to the documented schema.

    Schema: timestamp (ISO 8601 str), model (str), task_type (str),
    success (bool), reward (float).
    Aliases: "type" for task_type, "amount" for reward.
    If success is absent, it is inferred from reward > 0.
    Returns None if raw is not a dict.
    """
    if not isinstance(raw, dict):
        return None
    task_type = raw.get("task_type") or raw.get("type") or "unknown"
    model = raw.get("model") or "unknown"
    reward_raw = raw.get("reward", raw.get("amount", 0))
    try:
        reward = float(reward_raw)
    except (TypeError, ValueError):
        reward = 0.0
    if "success" in raw and raw.get("success") is not None:
        success = bool(raw.get("success"))
    else:
        success = reward > 0
    timestamp = raw.get("timestamp", "")
    if not isinstance(timestamp, str):
        timestamp = str(timestamp)
    return {
        "timestamp": timestamp,
        "dt": parse_timestamp(timestamp),
        "model": str(model),
        "task_type": str(task_type),
        "success": success,
        "reward": reward,
    }


def load_log(path):
    """Load a JSONL log. Returns (entries, skipped_count).

    Blank lines are ignored. Malformed lines (invalid JSON or a JSON
    value that is not an object) are skipped and counted.
    """
    entries = []
    skipped = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                skipped += 1
                continue
            entry = normalise_entry(raw)
            if entry is None:
                skipped += 1
                continue
            entries.append(entry)
    return entries, skipped


def aggregate(entries):
    """Aggregate entries by model, task type and hour of day.

    Each bucket: earnings (sum of reward), count, success.
    Hour buckets are keyed by two-digit hour ("08", "13", ...) taken
    from the entry timestamp; entries without a parseable timestamp
    are omitted from the by-hour breakdown only.
    """
    def new_bucket():
        return {"earnings": 0.0, "count": 0, "success": 0}

    by_model = defaultdict(new_bucket)
    by_type = defaultdict(new_bucket)
    by_hour = defaultdict(new_bucket)
    for e in entries:
        for bucket_map, key in ((by_model, e["model"]), (by_type, e["task_type"])):
            bucket_map[key]["earnings"] += e["reward"]
            bucket_map[key]["count"] += 1
            if e["success"]:
                bucket_map[key]["success"] += 1
        if e["dt"] is not None:
            hour_key = e["dt"].strftime("%H")
            by_hour[hour_key]["earnings"] += e["reward"]
            by_hour[hour_key]["count"] += 1
            if e["success"]:
                by_hour[hour_key]["success"] += 1
    return dict(by_model), dict(by_type), dict(by_hour)


def _success_rate(bucket):
    if not bucket or not bucket.get("count"):
        return 0.0
    return bucket["success"] / bucket["count"] * 100.0


def analyze_patterns(entries):
    """Success/fail counts and success-only rewards by model and task type.

    This is the scoring view of the log: reward is summed only over
    successful entries, matching the historical predictor's definition.
    """
    def new_bucket():
        return {"success": 0, "fail": 0, "reward": 0.0}

    by_model = defaultdict(new_bucket)
    by_type = defaultdict(new_bucket)
    for e in entries:
        for bucket_map, key in ((by_model, e["model"]), (by_type, e["task_type"])):
            if e["success"]:
                bucket_map[key]["success"] += 1
                bucket_map[key]["reward"] += e["reward"]
            else:
                bucket_map[key]["fail"] += 1
    return dict(by_model), dict(by_type)


def score_task(model, task_type, by_model, by_type):
    """Score a task 0-100 based on historical success rates.

    Weighted score: model success rate * 0.4 + task-type success
    rate * 0.6. An unknown model or task type contributes the neutral
    baseline (50). A bonus of +10 applies when the combined average
    success reward across the model and task type is above 50.
    The result is clamped to 0-100.
    """
    m = by_model.get(model, {"success": 0, "fail": 0, "reward": 0.0})
    t = by_type.get(task_type, {"success": 0, "fail": 0, "reward": 0.0})
    m_total = m["success"] + m["fail"]
    t_total = t["success"] + t["fail"]
    m_rate = m["success"] / m_total * 100.0 if m_total else NEUTRAL_BASELINE
    t_rate = t["success"] / t_total * 100.0 if t_total else NEUTRAL_BASELINE
    score = (m_rate * 0.4) + (t_rate * 0.6)
    avg_reward = (m["reward"] + t["reward"]) / max(m_total + t_total, 1)
    if avg_reward > HIGH_REWARD_THRESHOLD:
        score += HIGH_REWARD_BONUS
    return min(100.0, max(0.0, score))


def compute_velocity(entries, window_hours=6):
    """Trailing-window earnings velocity.

    The window is anchored to the latest timestamp in the log, not to
    wall-clock time, so results are reproducible on static logs.
    Only successful entries with reward > 0 count toward earnings.
    Returns a dict, or None if no entry has a parseable timestamp.
    """
    dated = [e for e in entries if e["dt"] is not None]
    if not dated:
        return None
    reference = max(e["dt"] for e in dated)
    window_seconds = float(window_hours) * 3600.0
    hourly = defaultdict(float)
    total = 0.0
    count = 0
    for e in dated:
        if not e["success"] or e["reward"] <= 0:
            continue
        age_seconds = (reference - e["dt"]).total_seconds()
        # Half-open window: (reference - window, reference]
        if 0 <= age_seconds < window_seconds:
            total += e["reward"]
            count += 1
            bucket = e["dt"].strftime("%Y-%m-%dT%H:00")
            hourly[bucket] += e["reward"]
    velocity = total / float(window_hours) if window_hours else 0.0
    return {
        "reference_time": reference.isoformat(),
        "window_hours": window_hours,
        "total": total,
        "velocity_per_hour": velocity,
        "entries_in_window": count,
        "hourly": dict(sorted(hourly.items())),
    }


def _bucket_rows(bucket_map):
    rows = []
    for key in sorted(bucket_map, key=lambda k: bucket_map[k]["earnings"], reverse=True):
        b = bucket_map[key]
        rows.append({
            "name": key,
            "earnings": b["earnings"],
            "count": b["count"],
            "success": b["success"],
            "success_rate": _success_rate(b),
        })
    return rows


def cmd_analyze(entries, skipped, unit, as_json):
    by_model, by_type, by_hour = aggregate(entries)
    if as_json:
        payload = {
            "total_entries": len(entries),
            "skipped_lines": skipped,
            "unit": unit,
            "by_model": _bucket_rows(by_model),
            "by_type": _bucket_rows(by_type),
            "by_hour": _bucket_rows(by_hour),
        }
        print(json.dumps(payload, indent=2))
        return 0
    print(f"EARNINGS ANALYZER - {len(entries)} entries ({skipped} skipped)")
    print("=" * 60)
    print("\nBy Model:")
    for row in _bucket_rows(by_model):
        print(f"  {row['name']:30s} {row['earnings']:>8.1f} {unit}  "
              f"({row['count']} tasks, {row['success_rate']:.0f}% success)")
    print("\nBy Task Type:")
    for row in _bucket_rows(by_type):
        print(f"  {row['name']:30s} {row['earnings']:>8.1f} {unit}  "
              f"({row['count']} tasks, {row['success_rate']:.0f}% success)")
    print("\nBy Hour:")
    for row in _bucket_rows(by_hour):
        print(f"  {row['name']}:00  -  {row['earnings']:>8.1f} {unit}  "
              f"({row['count']} tasks, {row['success_rate']:.0f}% success)")
    return 0


def cmd_velocity(entries, skipped, unit, window_hours, as_json):
    result = compute_velocity(entries, window_hours=window_hours)
    if result is None:
        print("No entries with a parseable timestamp.")
        return 1
    if as_json:
        payload = dict(result)
        payload["unit"] = unit
        payload["skipped_lines"] = skipped
        print(json.dumps(payload, indent=2))
        return 0
    print(f"EARNINGS VELOCITY - window {window_hours}h ending {result['reference_time']}")
    print("=" * 60)
    print(f"  Total ({window_hours}h): {result['total']:.1f} {unit}")
    print(f"  Velocity:   {result['velocity_per_hour']:.2f} {unit}/hour")
    print(f"  Entries in window: {result['entries_in_window']}")
    if result["hourly"]:
        print("\n  Hourly:")
        for bucket, amount in result["hourly"].items():
            print(f"    {bucket}  {amount:.1f} {unit}")
    return 0


def cmd_score(entries, model, task_type):
    by_model, by_type = analyze_patterns(entries)
    score = score_task(model, task_type, by_model, by_type)
    m = by_model.get(model, {"success": 0, "fail": 0, "reward": 0.0})
    t = by_type.get(task_type, {"success": 0, "fail": 0, "reward": 0.0})
    m_total = m["success"] + m["fail"]
    t_total = t["success"] + t["fail"]
    m_rate = m["success"] / m_total * 100.0 if m_total else NEUTRAL_BASELINE
    t_rate = t["success"] / t_total * 100.0 if t_total else NEUTRAL_BASELINE
    print(f"SCORE - model={model} task_type={task_type}")
    print("=" * 60)
    print(f"  Score: {score:.1f} / 100")
    print(f"  Model sample: {m_total} entries ({m['success']} success, "
          f"{m_rate:.0f}% success rate)")
    print(f"  Task type sample: {t_total} entries ({t['success']} success, "
          f"{t_rate:.0f}% success rate)")
    if not m_total:
        print("  Note: model not in log - neutral 50 baseline used for model rate.")
    if not t_total:
        print("  Note: task type not in log - neutral 50 baseline used for type rate.")
    return 0


def extract_subcommand(argv):
    """Pull the first bare subcommand token out of argv, if present."""
    args = list(argv)
    for token in SUBCOMMANDS:
        if token in args:
            args.remove(token)
            return token, args
    return "analyze", args


def build_parser():
    parser = argparse.ArgumentParser(
        prog="agent-earnings-pattern-analyzer",
        description="Analyze per-task agent earnings logs (JSONL).",
    )
    parser.add_argument("log", nargs="?", default=None,
                        help="Path to the JSONL earnings log.")
    parser.add_argument("--log", dest="log_flag", default=None,
                        help="Path to the JSONL earnings log (overrides positional).")
    parser.add_argument("--unit", default="credits",
                        help="Unit label used in output (default: credits).")
    parser.add_argument("--window-hours", type=float, default=6,
                        help="Velocity window in hours (default: 6).")
    parser.add_argument("--model", default=None, help="Model name (score).")
    parser.add_argument("--task-type", default=None, help="Task type (score).")
    parser.add_argument("--json", action="store_true",
                        help="Machine-readable JSON output (analyze/velocity).")
    return parser


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    subcommand, rest = extract_subcommand(raw_argv)
    parser = build_parser()
    args = parser.parse_args(rest)

    log_path = args.log_flag or args.log or os.environ.get("EARNINGS_LOG")
    if not log_path:
        parser.error("no log path: pass a positional path, --log PATH, "
                     "or set EARNINGS_LOG")
    if not os.path.exists(log_path):
        print(f"Log not found: {log_path}", file=sys.stderr)
        return 1

    entries, skipped = load_log(log_path)
    if not entries:
        print(f"No valid entries in {log_path} ({skipped} skipped)")
        return 1

    if subcommand == "velocity":
        return cmd_velocity(entries, skipped, args.unit, args.window_hours, args.json)
    if subcommand == "score":
        if not args.model or not args.task_type:
            parser.error("score requires --model and --task-type")
        return cmd_score(entries, args.model, args.task_type)
    return cmd_analyze(entries, skipped, args.unit, args.json)


if __name__ == "__main__":
    sys.exit(main())
