#!/usr/bin/env python3
"""Tests for agent-earnings-pattern-analyzer."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "agent-earnings-pattern-analyzer.py")
EXAMPLE_LOG = os.path.join(HERE, "example-log.jsonl")

spec = importlib.util.spec_from_file_location("analyzer", SCRIPT)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def write_log(lines):
    fh = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8")
    for line in lines:
        fh.write(line + "\n")
    fh.close()
    return fh.name


class LoaderTests(unittest.TestCase):
    def test_aliases_and_success_inference(self):
        path = write_log([
            json.dumps({"timestamp": "2026-01-15T08:00:00Z", "model": "model-a",
                        "type": "research", "amount": 7.5}),
            json.dumps({"timestamp": "2026-01-15T09:00:00Z", "model": "model-b",
                        "task_type": "code-review", "reward": 0}),
            json.dumps({"timestamp": "2026-01-15T10:00:00Z", "model": "model-b",
                        "task_type": "code-review", "success": True, "reward": 0}),
        ])
        try:
            entries, skipped = analyzer.load_log(path)
        finally:
            os.unlink(path)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(entries), 3)
        # Legacy aliases: "type" -> task_type, "amount" -> reward.
        self.assertEqual(entries[0]["task_type"], "research")
        self.assertEqual(entries[0]["reward"], 7.5)
        # Success absent + reward > 0 -> inferred True.
        self.assertTrue(entries[0]["success"])
        # Success absent + reward == 0 -> inferred False.
        self.assertFalse(entries[1]["success"])
        # Explicit success wins over the reward heuristic.
        self.assertTrue(entries[2]["success"])

    def test_malformed_lines_skipped_and_counted(self):
        path = write_log([
            json.dumps({"timestamp": "2026-01-15T08:00:00Z", "model": "model-a",
                        "task_type": "research", "success": True, "reward": 3}),
            "this is not json",
            "[1, 2, 3]",
            "",
            "{broken",
        ])
        try:
            entries, skipped = analyzer.load_log(path)
        finally:
            os.unlink(path)
        self.assertEqual(len(entries), 1)
        # Invalid JSON, non-object JSON, broken JSON = 3; blank ignored.
        self.assertEqual(skipped, 3)


class AggregationTests(unittest.TestCase):
    def test_by_model_math(self):
        raw = [
            {"timestamp": "2026-01-15T08:00:00Z", "model": "model-a",
             "task_type": "research", "success": True, "reward": 10},
            {"timestamp": "2026-01-15T09:00:00Z", "model": "model-a",
             "task_type": "research", "success": False, "reward": 0},
            {"timestamp": "2026-01-15T09:30:00Z", "model": "model-b",
             "task_type": "research", "success": True, "reward": 5},
        ]
        entries = [analyzer.normalise_entry(r) for r in raw]
        by_model, by_type, by_hour = analyzer.aggregate(entries)
        self.assertEqual(by_model["model-a"]["earnings"], 10.0)
        self.assertEqual(by_model["model-a"]["count"], 2)
        self.assertEqual(by_model["model-a"]["success"], 1)
        self.assertEqual(by_model["model-b"]["earnings"], 5.0)
        self.assertEqual(by_type["research"]["count"], 3)
        self.assertEqual(by_hour["08"]["count"], 1)
        self.assertEqual(by_hour["09"]["count"], 2)


class VelocityTests(unittest.TestCase):
    def test_velocity_math_anchored_to_latest_entry(self):
        raw = [
            {"timestamp": "2026-01-15T06:00:00Z", "model": "model-a",
             "task_type": "research", "success": True, "reward": 999},
            {"timestamp": "2026-01-15T11:00:00Z", "model": "model-a",
             "task_type": "research", "success": True, "reward": 10},
            {"timestamp": "2026-01-15T12:00:00Z", "model": "model-a",
             "task_type": "research", "success": True, "reward": 20},
            {"timestamp": "2026-01-15T12:00:00Z", "model": "model-a",
             "task_type": "research", "success": False, "reward": 50},
        ]
        entries = [analyzer.normalise_entry(r) for r in raw]
        result = analyzer.compute_velocity(entries, window_hours=6)
        self.assertIsNotNone(result)
        self.assertEqual(result["reference_time"], "2026-01-15T12:00:00+00:00")
        # Only the 11:00 and 12:00 successes are inside the 6h window
        # ending at the latest entry (12:00): 10 + 20 = 30.
        self.assertEqual(result["total"], 30.0)
        self.assertEqual(result["velocity_per_hour"], 5.0)
        self.assertEqual(result["entries_in_window"], 2)


class ScoreTests(unittest.TestCase):
    def setUp(self):
        raw = []
        for _ in range(4):
            raw.append({"timestamp": "2026-01-15T08:00:00Z", "model": "model-a",
                        "task_type": "research", "success": True, "reward": 10})
        raw.append({"timestamp": "2026-01-15T09:00:00Z", "model": "model-b",
                    "task_type": "code-review", "success": False, "reward": 0})
        entries = [analyzer.normalise_entry(r) for r in raw]
        self.by_model, self.by_type = analyzer.analyze_patterns(entries)

    def test_known_good_scores_higher_than_unknown(self):
        good = analyzer.score_task("model-a", "research", self.by_model, self.by_type)
        unknown = analyzer.score_task("nope", "nope", self.by_model, self.by_type)
        self.assertEqual(good, 100.0)
        self.assertGreater(good, unknown)

    def test_unknown_is_neutral_baseline(self):
        unknown = analyzer.score_task("nope", "nope", self.by_model, self.by_type)
        self.assertEqual(unknown, 50.0)

    def test_known_bad_scores_low(self):
        bad = analyzer.score_task("model-b", "code-review", self.by_model, self.by_type)
        self.assertEqual(bad, 0.0)


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        return subprocess.run(
            [sys.executable, SCRIPT, *argv],
            capture_output=True, text=True, timeout=30)

    def test_cli_analyze_on_example_log(self):
        proc = self.run_cli(EXAMPLE_LOG, "analyze")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("By Model:", proc.stdout)
        self.assertIn("model-a", proc.stdout)

    def test_cli_default_subcommand_is_analyze(self):
        proc = self.run_cli(EXAMPLE_LOG)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("By Model:", proc.stdout)

    def test_cli_score_on_example_log(self):
        proc = self.run_cli(EXAMPLE_LOG, "score",
                            "--model", "model-a", "--task-type", "research")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Score:", proc.stdout)
        self.assertIn("Model sample:", proc.stdout)

    def test_cli_velocity_on_example_log(self):
        proc = self.run_cli(EXAMPLE_LOG, "velocity")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("Velocity:", proc.stdout)


if __name__ == "__main__":
    unittest.main()
