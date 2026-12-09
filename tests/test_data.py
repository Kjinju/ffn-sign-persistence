import hashlib
import json
from pathlib import Path
import unittest

from ffn_data import BOS, CONTEXT, EOS, PAD, UNK, WindowDataset, _scratch_directory, load_metadata, prepare_data


def article(title, *paragraphs):
    return {
        "title": title,
        "paragraphs": [{"context": context, "qas": [{"question": "질문전용字"}]} for context in paragraphs],
    }


def source(path, articles):
    path.write_text(json.dumps({"data": articles}, ensure_ascii=False), encoding="utf-8")
    return path


class KorQuADDataTests(unittest.TestCase):
    def test_priority_normalization_split_and_provenance(self):
        titles = [f"기사 {i}" for i in range(12)]
        ranked = sorted(titles, key=lambda t: (hashlib.sha256(t.encode()).digest(), t))
        val_title, train_title = ranked[:2]
        rows = [article(t, "일반 " + t) for t in titles]
        rows += [
            article(train_title, "검증중복", "시험중복", "처음\n   문단", "처음 문단"),
            article(val_title, "검증중복", "시험중복", "검증Ω"),
            article("  가  ", "유출 방지"),
            article("   ", "빈제목"),
            article(train_title, "\r\n  "),
        ]
        with _scratch_directory(Path.cwd()) as base:
            train = source(base / "train.json", rows)
            dev = source(base / "dev.json", [article("가", "시험중복", "처음\t시험", "시험중복")])
            root = base / "corpus"
            meta = prepare_data(root, train, dev)
            self.assertEqual(meta, load_metadata(root))
            self.assertEqual(meta["sources"]["train"]["sha256"], hashlib.sha256(train.read_bytes()).hexdigest())
            self.assertEqual(meta["sources"]["dev"]["filename"], "dev.json")
            self.assertEqual(meta["sources"]["train"]["source"], str(train.resolve()))
            self.assertEqual(prepare_data(root, train, dev), meta)
            artifacts = root / meta["artifacts_dir"]
            assignments = json.loads((artifacts / "title_splits.json").read_text(encoding="utf-8"))
            self.assertEqual(assignments["val"], [val_title])
            self.assertEqual(assignments["train"], ranked[1:])
            self.assertEqual(assignments["test"], ["가"])
            exclusions = meta["exclusions"]
            self.assertEqual(exclusions["train_paragraphs_with_dev_title"], 1)
            self.assertEqual(exclusions["source_counts"]["train"]["empty_title_paragraphs"], 1)
            self.assertEqual(exclusions["source_counts"]["train"]["empty_context_paragraphs"], 1)
            self.assertEqual(exclusions["duplicate_paragraphs"], {
                "train": {"train": 1, "val": 1, "test": 1}, "val": {"test": 1}, "test": {"test": 1},
            })
            vocab = json.loads((artifacts / "vocab.json").read_text(encoding="utf-8"))["char_to_id"]
            self.assertEqual(list(vocab), sorted(vocab))
            self.assertEqual(list(vocab.values()), list(range(4, meta["vocab_size"])))
            self.assertIn(" ", vocab)
            self.assertNotIn("Ω", vocab)
            self.assertNotIn("字", vocab)
            test_rows = [json.loads(line) for line in (artifacts / "test.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["paragraph_index"] for row in test_rows], [0, 1])
            self.assertEqual(test_rows[1]["context_sha256"], hashlib.sha256("처음 시험".encode()).hexdigest())
            test_data = WindowDataset(root, "test")
            self.assertIn(UNK, test_data[0][1].tolist())
            del test_data  # release the Windows file mapping before removing the temporary directory

    def test_windows_count_every_target_once_and_pad_independently(self):
        paragraphs = ["가\n\t 나", "나" * 127, "나" * 128, "가" * 256]
        with _scratch_directory(Path.cwd()) as base:
            train = source(base / "train.json", [article("학습", *paragraphs)])
            dev = source(base / "dev.json", [article("시험", "새")])
            meta = prepare_data(base / "data", train, dev)
            root = base / "data"
            data = WindowDataset(root, "train")
            self.assertEqual(len(data), 1 + 1 + 2 + 3)
            vocab_path = root / meta["artifacts_dir"] / "vocab.json"
            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))["char_to_id"]
            normalized = ["가 나", *paragraphs[1:]]
            window_number = targets = 0
            for paragraph in normalized:
                ids = [BOS] + [vocab[c] for c in paragraph] + [EOS]
                actual = []
                for start in range(0, len(ids) - 1, CONTEXT):
                    x, y = data[window_number]
                    self.assertEqual(tuple(x.shape), (CONTEXT,))
                    self.assertEqual(tuple(y.shape), (CONTEXT,))
                    size = min(CONTEXT, len(ids) - 1 - start)
                    self.assertEqual(x[:size].tolist(), ids[start:start + size])
                    self.assertEqual(x[size:].tolist(), [PAD] * (CONTEXT - size))
                    self.assertEqual(y[size:].tolist(), [PAD] * (CONTEXT - size))
                    actual.extend(y[:size].tolist())
                    targets += size
                    window_number += 1
                self.assertEqual(actual, ids[1:])
            self.assertEqual(targets, meta["splits"]["train"]["targets"])
            self.assertEqual(targets, sum(len(s) + 1 for s in normalized))
            self.assertEqual(len(WindowDataset(root, "val")), 0)
            with self.assertRaises(IndexError):
                data[len(data)]
            del data

    def test_pinned_metadata_keeps_original_corpus(self):
        with _scratch_directory(Path.cwd()) as base:
            root = base / "corpus"
            train = source(base / "train.json", [article("학습", "하나")])
            dev = source(base / "dev.json", [article("시험", "둘")])
            original = prepare_data(root, train, dev)
            source(train, [article("학습", "하나", "새로운 문단")])
            replacement = prepare_data(root, train, dev)
            self.assertNotEqual(original["fingerprint"], replacement["fingerprint"])
            self.assertEqual(len(WindowDataset(root, "train", metadata=original)), 1)
            self.assertEqual(len(WindowDataset(root, "train")), 2)


if __name__ == "__main__":
    unittest.main()
