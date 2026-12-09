from collections import Counter
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import experiment as exp
from ffn_data import _scratch_directory, prepare_data


SEEDS = (11, 22, 33)
CANDIDATES = ("depth", "negative")
MODELS = ("B", "C", *CANDIDATES)


def snapshot(directory):
    """Check that even rewriting an existing reference with identical bytes is detected."""
    return {
        p.relative_to(directory): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in directory.rglob("*") if p.is_file()
    }


@contextmanager
def training_passes():
    counts = Counter()
    original = exp.run_pass

    def counted(model, *args, **kwargs):
        if kwargs.get("optimizer") is not None:
            counts[model.variant] += 1
        return original(model, *args, **kwargs)

    with patch.object(exp, "run_pass", new=counted):
        yield counts


class FollowupWorkflowTests(unittest.TestCase):
    def setUp(self):
        scratch = _scratch_directory(Path.cwd())
        self.root = scratch.__enter__()
        self.addCleanup(scratch.__exit__, None, None, None)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.baseline = self.root / "original"
        self.run_dir = self.root / "followup"
        self.data_dir = self.root / "data"
        for name, ids in (("train", range(10)), ("dev", [30])):
            articles = [{"title": f"제목{i}", "paragraphs": [{"context": f"단락 {i}"}]} for i in ids]
            (self.root / f"{name}.json").write_text(json.dumps({"data": articles}), encoding="utf-8")
        self.meta = prepare_data(self.data_dir, self.root / "train.json", self.root / "dev.json")
        # Neither fitting the controls nor running the candidates can now load a holdout window.
        artifacts = self.data_dir / self.meta["artifacts_dir"]
        for filename in ("test.ids.npy", "test.offsets.npy", "test.jsonl"):
            (artifacts / filename).unlink()

    def followup(self, run_dir=None):
        exp.main(["followup", "--data-dir", str(self.data_dir), "--baseline-dir", str(self.baseline),
                  "--run-dir", str(run_dir or self.run_dir), "--device", "cpu"])

    def check_validation_outputs(self):
        training = exp.read_json(self.run_dir / "training.json")
        histories = {(r["seed"], r["model"]): r["history"] for r in training}
        self.assertEqual(len(training), 12)
        self.assertEqual(set(histories), {(s, m) for s in SEEDS for m in MODELS})
        for history in histories.values():
            self.assertEqual([e["epoch"] for e in history], [1, 2, 3])
            for e in history:
                for split in ("train", "val"):
                    self.assertEqual(e[split]["tokens"], self.meta["splits"][split]["targets"])
        report = exp.read_json(self.run_dir / "validation.json")
        self.assertTrue((self.run_dir / "validation.md").is_file())
        self.assertEqual(report["split"], "val")
        self.assertEqual(report["epoch"], 3)
        self.assertEqual(report["validation_tokens_per_record"], self.meta["splits"]["val"]["targets"])
        self.assertEqual([r["seed"] for r in report["per_seed"]], list(SEEDS))
        for row in report["per_seed"]:
            for model in MODELS:
                expected = histories[row["seed"], model][-1]["val"]["loss"]
                self.assertEqual(row[model], expected)
            for model in CANDIDATES:
                for reference in ("B", "C"):
                    delta = f"{model}-{reference}"
                    self.assertAlmostEqual(row[delta], row[model] - row[reference])
                    self.assertAlmostEqual(report["mean"][delta], sum(r[delta] for r in report["per_seed"]) / 3)
        self.assertFalse((self.run_dir / "test").exists())
        return histories

    def test_reuse_controls_read_only_and_cached_rerun(self):
        exp.main(["train", "--data-dir", str(self.data_dir), "--run-dir", str(self.baseline), "--device", "cpu"])
        # Results from the original holdout are deliberately unreadable as JSON.
        (self.baseline / "test").mkdir()
        (self.baseline / "test" / "11-B.json").write_text("unavailable", encoding="utf-8")
        (self.baseline / "summary.json").write_text("unavailable", encoding="utf-8")
        original_files = snapshot(self.baseline)
        controls = {
            (r["seed"], r["model"]): r["history"] for r in exp.read_json(self.baseline / "training.json")
            if r["model"] in ("B", "C")
        }
        with training_passes() as counts:
            self.followup()
        self.assertEqual(counts, {"depth": 9, "negative": 9})
        histories = self.check_validation_outputs()
        for key, original in controls.items():
            self.assertEqual(histories[key], original)
        checkpoints = self.run_dir / "checkpoints"
        checkpoint_files = snapshot(checkpoints)
        self.assertEqual(set(checkpoint_files), {Path(f"{s}-{m}.pt") for s in SEEDS for m in CANDIDATES})
        with patch.object(exp, "run_pass", side_effect=AssertionError("A completed run was repeated")):
            self.followup()
        self.assertEqual(snapshot(checkpoints), checkpoint_files)
        self.assertEqual(snapshot(self.baseline), original_files)
        self.assertEqual(histories, self.check_validation_outputs())

    def test_train_all_four_without_baseline(self):
        with training_passes() as counts:
            self.followup()
        self.assertEqual(counts, {model: 9 for model in MODELS})
        self.assertFalse(self.baseline.exists())
        checkpoints = self.run_dir / "checkpoints"
        self.assertEqual({p.stem for p in checkpoints.glob("*.pt")}, {f"{s}-{m}" for s in SEEDS for m in MODELS})
        self.check_validation_outputs()

    def test_reject_baseline_as_destination_and_incompatible_historical_plan(self):
        plan = exp.experiment_plan(self.meta)
        exp.save_json(self.baseline / "plan.json", plan)
        before = snapshot(self.baseline)
        with self.assertRaises(ValueError):
            self.followup(self.baseline)
        self.assertEqual(snapshot(self.baseline), before)
        plan["batch_size"] = 1
        exp.save_json(self.baseline / "plan.json", plan)
        with patch.object(exp, "run_pass", side_effect=AssertionError("Incompatible baseline triggered training")):
            with self.assertRaises(ValueError):
                self.followup()
        self.assertFalse((self.run_dir / "training.json").exists())


if __name__ == "__main__":
    unittest.main()
