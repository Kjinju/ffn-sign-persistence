from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import torch

import experiment as exp
from ffn_data import _scratch_directory, load_metadata, prepare_data


MODELS = ("bilinear", "bilinear_transfer", "bilinear_shuffled")
SEEDS = (11, 22, 33)


def weights_signature(weights):
    return {
        name: (tuple(t.shape), hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).digest())
        for name, t in weights.items()
    }


class BilinearWorkflowTests(unittest.TestCase):
    def setUp(self):
        scratch = _scratch_directory(Path.cwd())
        self.root = scratch.__enter__()
        self.addCleanup(scratch.__exit__, None, None, None)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)  # Exercise the default runs/bilinear path inside the synthetic workspace.
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.data = self.root / "data"
        self.run_dir = self.root / "runs" / "bilinear"
        for name, titles in (("train", range(12)), ("dev", [99])):
            articles = [{"title": f"제목 {n}", "paragraphs": [{"context": f"한글 {n} 문단"}]} for n in titles]
            (self.root / f"{name}.json").write_text(json.dumps({"data": articles}), encoding="utf-8")
        self.args = ["bilinear", "--data-dir", str(self.data), "--device", "cpu"]

    def test_paired_runs_shuffle_streams_and_exact_resume(self):
        def prepare_without_test_windows(*args, **kwargs):
            meta = prepare_data(*args, **kwargs)
            directory = self.data / meta["artifacts_dir"]
            for filename in ("test.ids.npy", "test.offsets.npy", "test.jsonl"):
                (directory / filename).unlink()
            return meta

        initial_weights = {}
        first_epoch = self.root / "shuffled-epoch-one.pt"
        original_save = exp.save_checkpoint

        def observe_checkpoint(path, state):
            original_save(path, state)
            if state["epoch"] == 0:
                initial_weights[state["seed"], state["model"]] = weights_signature(state["weights"])
            if (state["seed"], state["model"], state["epoch"]) == (33, "bilinear_shuffled", 1):
                shutil.copyfile(path, first_epoch)

        passes = defaultdict(list)
        original_pass = exp.run_pass

        def observe_pass(model, batches, *args, **kwargs):
            training = kwargs.get("optimizer") is not None
            passes[model.variant, training].append((tuple(batches.sampler), kwargs.get("shuffle_seed")))
            return original_pass(model, batches, *args, **kwargs)

        sources = ["--train-json", str(self.root / "train.json"), "--dev-json", str(self.root / "dev.json")]
        with (patch.object(exp, "prepare_data", new=prepare_without_test_windows),
              patch.object(exp, "save_checkpoint", new=observe_checkpoint),
              patch.object(exp, "run_pass", new=observe_pass)):
            exp.main([*self.args, *sources])

        meta = load_metadata(self.data)
        train_windows = meta["splits"]["train"]["windows"]
        val_order = tuple(range(meta["splits"]["val"]["windows"]))
        keys = {(s, m) for s in SEEDS for m in MODELS}
        self.assertEqual(set(initial_weights), keys)
        for seed in SEEDS:
            for variant in MODELS[1:]:
                self.assertEqual(initial_weights[seed, variant], initial_weights[seed, "bilinear"])
        self.assertNotEqual(initial_weights[11, "bilinear"], initial_weights[22, "bilinear"])
        for variant in MODELS:
            expected_train, expected_val = [], []
            for seed in SEEDS:
                for epoch in (1, 2, 3):
                    rng = torch.Generator().manual_seed(seed + epoch)
                    order = tuple(torch.randperm(train_windows, generator=rng).tolist())
                    expected_train.append((order, seed * 1000 + epoch if variant == "bilinear_shuffled" else None))
                    expected_val.append((val_order, seed * 1000 if variant == "bilinear_shuffled" else None))
            self.assertEqual(passes[variant, True], expected_train)
            self.assertEqual(passes[variant, False], expected_val)

        checkpoints = self.run_dir / "checkpoints"
        self.assertEqual({p.stem for p in checkpoints.glob("*.pt")}, {f"{s}-{v}" for s, v in keys})
        records = exp.read_json(self.run_dir / "training.json")
        self.assertEqual(len(records), 9)
        self.assertEqual({(r["seed"], r["model"]) for r in records}, keys)
        final_losses = {}
        for row in records:
            self.assertEqual(row["ffn_weights"], 4 * 18432)
            self.assertEqual([e["epoch"] for e in row["history"]], [1, 2, 3])
            for epoch in row["history"]:
                for split in ("train", "val"):
                    self.assertEqual(epoch[split]["tokens"], meta["splits"][split]["targets"])
            final_losses[row["seed"], row["model"]] = row["history"][-1]["val"]["loss"]
        report = exp.read_json(self.run_dir / "validation.json")
        self.assertEqual((report["split"], report["epoch"]), ("val", 3))
        self.assertEqual([r["seed"] for r in report["per_seed"]], list(SEEDS))
        for row in report["per_seed"]:
            for variant in MODELS:
                self.assertEqual(row[variant], final_losses[row["seed"], variant])
            self.assertAlmostEqual(row["bilinear_transfer-bilinear_shuffled"],
                                   row["bilinear_transfer"] - row["bilinear_shuffled"])
        self.assertTrue((self.run_dir / "validation.md").is_file())
        self.assertFalse((self.run_dir / "test").exists())

        # Recreate the persisted state at the first epoch of the last of the nine runs.
        resumed = self.root / "resumed"
        resumed.mkdir()
        shutil.copyfile(self.run_dir / "plan.json", resumed / "plan.json")
        shutil.copytree(checkpoints, resumed / "checkpoints")
        last_filename = "33-bilinear_shuffled.pt"
        shutil.copyfile(first_epoch, resumed / "checkpoints" / last_filename)
        torch.manual_seed(123456)
        passes.clear()
        with patch.object(exp, "run_pass", new=observe_pass):
            exp.main([*self.args, "--run-dir", str(resumed)])
        self.assertEqual(set(passes), {("bilinear_shuffled", True), ("bilinear_shuffled", False)})
        self.assertEqual([seed for _, seed in passes["bilinear_shuffled", True]], [33002, 33003])
        self.assertEqual([seed for _, seed in passes["bilinear_shuffled", False]], [33000, 33000])
        full = torch.load(checkpoints / last_filename, weights_only=True)
        restored = torch.load(resumed / "checkpoints" / last_filename, weights_only=True)
        self.assertEqual(weights_signature(restored["weights"]), weights_signature(full["weights"]))
        self.assertEqual(restored["history"], full["history"])
        self.assertEqual(exp.read_json(resumed / "validation.json"), report)
        with patch.object(exp, "run_pass", side_effect=AssertionError("Completed bilinear run was repeated")):
            exp.main(self.args)


if __name__ == "__main__":
    unittest.main()
