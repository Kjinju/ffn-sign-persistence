from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import call, patch

import torch

import reproduce
from ffn_data import _scratch_directory


class ReproductionTests(unittest.TestCase):
    def test_digest_compares_measurements_and_ignores_local_provenance(self):
        epoch = {"epoch": 1, "train": {"loss": 3.1, "tokens": 4}, "val": {"loss": 3.2, "tokens": 2}}
        record = {"seed": 11, "model": "B", "parameters": 10, "ffn_weights": 4, "history": [epoch]}
        report = {"per_seed": [{"seed": 11, "B": 3.2}], "mean": {"B": 3.2}, "test_tokens_per_record": 2}
        original = reproduce.result_digest([record], report)
        other = deepcopy(record)
        other["source"] = {"checkpoint": "somewhere-else"}
        other["history"][0]["runtime"] = {"device_name": "another machine"}
        self.assertEqual(reproduce.result_digest([other], report), original)
        other["history"][0]["val"]["loss"] += 0.001
        self.assertNotEqual(reproduce.result_digest([other], report), original)
        self.assertNotEqual(reproduce.result_digest([record], {**report, "test_tokens_per_record": 3}), original)

    def test_each_stage_uses_the_requested_output_and_matching_baseline(self):
        data = Path("corpus")
        output = Path("fresh-run")
        args = ["--data-dir", str(data), "--output-dir", str(output), "--device", "cpu"]
        options = ["--data-dir", str(data), "--device", "cpu"]
        with patch.object(reproduce, "prepare_data", return_value={"fingerprint": reproduce.DATA_FINGERPRINT}), \
             patch.object(reproduce, "run_stage") as run, patch.object(reproduce, "write_paper_tables") as tables, \
             patch.object(reproduce, "verify_results", return_value=True) as verify:
            self.assertEqual(reproduce.main(args), 0)
        self.assertEqual(run.call_args_list, [
            call(["run", *options, "--run-dir", str(output / "main")]),
            call(["followup", *options, "--run-dir", str(output / "followup"), "--baseline-dir", str(output / "main")]),
            call(["bilinear", *options, "--run-dir", str(output / "bilinear")]),
        ])
        verify.assert_called_once_with(output)
        tables.assert_called_once_with(output, {"fingerprint": reproduce.DATA_FINGERPRINT})

    def test_different_data_stops_before_training(self):
        with patch.object(reproduce, "prepare_data", return_value={"fingerprint": "other"}), \
             patch.object(reproduce, "run_stage") as run:
            with self.assertRaises(SystemExit) as error:
                reproduce.main([])
        self.assertEqual(error.exception.code, 2)
        run.assert_not_called()

    def test_verify_only_reports_mismatch_without_loading_data_or_training(self):
        with patch.object(reproduce, "prepare_data") as prepare, patch.object(reproduce, "run_stage") as run, \
             patch.object(reproduce, "verify_results", return_value=False) as verify:
            self.assertEqual(reproduce.main(["--verify-only", "--output-dir", "saved"]), 1)
        prepare.assert_not_called()
        run.assert_not_called()
        verify.assert_called_once_with(Path("saved"))

    def test_all_seven_tables_are_computed_from_the_current_run(self):
        with _scratch_directory(Path.cwd()) as root:
            data = root / "data"
            raw = data / "raw"
            raw.mkdir(parents=True)
            for split, numbers in (("train", range(12)), ("dev", [20, 21])):
                articles = [{"title": f"기사 {i}", "paragraphs": [{"context": f"예문 {i}"}]} for i in numbers]
                (raw / f"KorQuAD_v1.0_{split}.json").write_text(json.dumps({"data": articles}), encoding="utf-8")
            meta = reproduce.prepare_data(data)
            output = root / "run"
            self.addCleanup(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(1)
            with patch.object(reproduce, "DATA_FINGERPRINT", meta["fingerprint"]):
                code = reproduce.main(["--device", "cpu", "--data-dir", str(data), "--output-dir", str(output)])
            self.assertEqual(code, 1)  # The synthetic corpus must not match the reference measurements.
            text = (output / "paper-tables.md").read_text(encoding="utf-8")
            self.assertEqual(text.count("## 표 "), 7)
            metrics = json.loads((output / "main" / "summary.json").read_text(encoding="utf-8"))
            self.assertIn(f"| 평균 | {metrics['mean']['A']:.5f} | {metrics['mean']['B']:.5f}", text)
            size = meta["splits"]["test"]
            self.assertIn(f"| 시험 | {size['titles']} | {size['paragraphs']} | {size['windows']} | {size['targets']} |", text)


if __name__ == "__main__":
    unittest.main()
