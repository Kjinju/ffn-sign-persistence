import json
from pathlib import Path
import unittest
from uuid import uuid4

from ffn_report import build_report, write_bilinear_report, write_followup_report, write_report


def sample_records():
    records = []
    for i, seed in enumerate((11, 22, 33)):
        for model, loss in (("A", 1.0), ("B", 1.5), ("C", 1.25)):
            record = {"seed": seed, "model": model, "test_loss": loss + i, "test_tokens": 2}
            if model == "C":
                record["scale_counts"] = [[12, 24, 48, 96, 12] for _ in range(4)]
            records.append(record)
    return records


class TestReport(unittest.TestCase):
    def test_paired_differences_and_valid_coordinate_denominators(self):
        summary = build_report(reversed(sample_records()))
        self.assertEqual([r["seed"] for r in summary["per_seed"]], [11, 22, 33])
        self.assertEqual(summary["mean"], {
            "A": 2.0, "B": 2.5, "C": 2.25, "B-A": 0.5, "C-B": -0.25, "C-A": 0.25,
        })
        self.assertEqual(summary["c_vs_b_seeds"]["lower"], [11, 22, 33])
        self.assertIn("A < C < B", " ".join(summary["interpretation_ko"]))
        self.assertEqual(len(summary["c_scale_by_layer"]), 12)
        layer = summary["c_scale_by_layer"][-1]
        self.assertEqual((layer["seed"], layer["layer"], layer["valid_coordinates"]), (33, 4, 192))
        self.assertEqual(layer["fractions"]["zero"], 0.0625)
        self.assertEqual(layer["fractions"]["1"], 0.5)
        self.assertEqual(sum(layer["fractions"].values()), 1)

    def test_mixed_or_tied_directions(self):
        records = sample_records()
        records[5]["test_loss"] = records[4]["test_loss"]
        records[8]["test_loss"] = records[7]["test_loss"] + 1
        summary = build_report(records)
        self.assertEqual(summary["c_vs_b_seeds"], {"lower": [11], "equal": [22], "higher": [33]})

    def test_reject_partial_duplicate_or_incompatible_records(self):
        records = sample_records()
        with self.assertRaisesRegex(ValueError, "Missing"):
            build_report(records[:-1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_report(records + records[:1])
        records[2]["scale_counts"][0][4] += 1
        with self.assertRaisesRegex(ValueError, "192"):
            build_report(records)
        records[3]["test_tokens"] = 3
        with self.assertRaisesRegex(ValueError, "tokens"):
            build_report(records)

    def test_saved_outputs(self):
        records = sample_records()
        out = Path.cwd() / f".ffn-report-{uuid4().hex}"
        try:
            write_report(records, out)
            self.assertEqual(json.loads((out / "summary.json").read_text("utf-8")), build_report(records))
            markdown = (out / "report.md").read_text("utf-8")
            self.assertIn("C−B", markdown)
            self.assertIn("평균 | 2 | 2.5 | 2.25", markdown)
            self.assertIn("최종합 0", markdown)
        finally:
            (out / "summary.json").unlink(missing_ok=True)
            (out / "report.md").unlink(missing_ok=True)
            if out.exists():
                out.rmdir()


def sample_validation_records(losses_by_model=None):
    if losses_by_model is None:
        losses_by_model = {
            "B": (2.0, 2.0, 2.0), "C": (1.75, 1.75, 1.75),
            "depth": (1.5, 1.75, 2.0), "negative": (2.25, 2.0, 1.75),
        }
    records = []
    for i, seed in enumerate((11, 22, 33)):
        for model, losses in losses_by_model.items():
            records.append({
                "seed": seed, "model": model, "epoch": 3, "parameters": 100, "ffn_weights": 10,
                "history": [
                    {
                        "epoch": epoch,
                        "train": {"loss": 0.8, "tokens": 30},
                        "val": {"loss": losses[i] if epoch == 3 else 0.5, "tokens": 5},
                        "runtime": {},
                    }
                    for epoch in (1, 2, 3)
                ],
            })
    return records


class TestFollowupReport(unittest.TestCase):
    def setUp(self):
        self.out = Path.cwd() / f".ffn-followup-report-{uuid4().hex}"

    def tearDown(self):
        if self.out.exists():
            for path in self.out.iterdir():
                path.unlink()
            self.out.rmdir()

    def test_validation_pairings_and_directions_leave_legacy_outputs_intact(self):
        self.out.mkdir()
        for name in ("report.md", "summary.json"):
            (self.out / name).write_text("existing", encoding="utf-8")
        write_followup_report(reversed(sample_validation_records()), self.out, expected_tokens=5)
        for name in ("report.md", "summary.json"):
            self.assertEqual((self.out / name).read_text("utf-8"), "existing")
        summary = json.loads((self.out / "validation.json").read_text("utf-8"))
        self.assertEqual((summary["split"], summary["epoch"], summary["validation_tokens_per_record"]), ("val", 3, 5))
        self.assertEqual([r["seed"] for r in summary["per_seed"]], [11, 22, 33])
        self.assertEqual(summary["mean"], {
            "B": 2, "C": 1.75, "depth": 1.75, "negative": 2,
            "depth-B": -0.25, "depth-C": 0, "negative-B": 0, "negative-C": 0.25,
        })
        self.assertEqual(summary["directions"]["depth-C"], {"lower": [11], "equal": [22], "higher": [33]})
        self.assertEqual(summary["directions"]["negative-B"], {"lower": [33], "equal": [22], "higher": [11]})
        markdown = (self.out / "validation.md").read_text("utf-8")
        for text in ("부호 반전 깊이", "음수만 감쇠", "3번째 에포크", "검증", "nat"):
            self.assertIn(text, markdown)

    def test_requires_all_pairs_and_complete_epochs(self):
        records = sample_validation_records()
        for invalid in (records[:-1], records + records[:1]):
            with self.assertRaises(ValueError):
                write_followup_report(invalid, self.out, expected_tokens=5)
        records[0]["history"][1]["epoch"] = 1
        with self.assertRaisesRegex(ValueError, "epochs"):
            write_followup_report(records, self.out, expected_tokens=5)
        self.assertFalse(self.out.exists())

    def test_checks_earlier_validation_and_training_metrics(self):
        for split, key, value in (
            ("val", "tokens", 4), ("val", "loss", float("nan")),
            ("train", "tokens", 0), ("train", "loss", float("inf")),
        ):
            with self.subTest(split=split, key=key, value=value):
                records = sample_validation_records()
                records[-1]["history"][0][split][key] = value
                with self.assertRaises(ValueError):
                    write_followup_report(records, self.out, expected_tokens=5)
        self.assertFalse(self.out.exists())

    def test_bilinear_validation_report(self):
        records = sample_validation_records({
            "bilinear": (2.0, 2.0, 2.0), "bilinear_transfer": (1.5, 2.0, 2.5),
            "bilinear_shuffled": (1.75, 2.25, 2.0),
        })
        write_bilinear_report(reversed(records), self.out, expected_tokens=5)
        summary = json.loads((self.out / "validation.json").read_text("utf-8"))
        roles = summary["comparison_roles"]
        self.assertEqual(roles, {
            "primary": "bilinear_transfer-bilinear",
            "mechanism": "bilinear_transfer-bilinear_shuffled",
            "auxiliary": "bilinear_shuffled-bilinear",
        })
        self.assertEqual([r["seed"] for r in summary["per_seed"]], [11, 22, 33])
        first = summary["per_seed"][0]
        self.assertEqual([first[key] for key in roles.values()], [-0.5, -0.25, -0.25])
        self.assertEqual(summary["mean"], {
            "bilinear": 2, "bilinear_transfer": 2, "bilinear_shuffled": 2,
            roles["primary"]: 0, roles["mechanism"]: 0, roles["auxiliary"]: 0,
        })
        self.assertEqual(summary["directions"][roles["primary"]], {"lower": [11], "equal": [22], "higher": [33]})
        self.assertEqual(summary["directions"][roles["mechanism"]], {"lower": [11, 22], "equal": [], "higher": [33]})
        self.assertEqual(summary["directions"][roles["auxiliary"]], {"lower": [11], "equal": [33], "higher": [22]})
        markdown = (self.out / "validation.md").read_text("utf-8")
        for text in ("전달 − 곱셈형 기본 (주 비교)", "전달 − 길이를 섞은 전달 (길이와 좌표의 대응 효과)",
                     "길이를 섞은 전달 − 곱셈형 기본 (보조 비교)", "3번째 에포크"):
            self.assertIn(text, markdown)

    def test_bilinear_rejects_incomplete_or_wrong_experiment(self):
        records = sample_validation_records(dict.fromkeys(
            ("bilinear", "bilinear_transfer", "bilinear_shuffled"), (2, 2, 2),
        ))
        for invalid in (records[:-1], records + records[:1], sample_validation_records()):
            with self.assertRaises(ValueError):
                write_bilinear_report(invalid, self.out, expected_tokens=5)
        records[-1]["history"][0]["val"]["tokens"] = 1
        with self.assertRaisesRegex(ValueError, "tokens"):
            write_bilinear_report(records, self.out, expected_tokens=5)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
