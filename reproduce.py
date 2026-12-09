"""Train the three FFN comparisons and check their numerical results."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from experiment import CONTROLS, MODELS, main as run_stage, read_json
from ffn_data import prepare_data
from ffn_model import BILINEAR_VARIANTS, FOLLOWUP_VARIANTS
from paper_tables import write_paper_tables


DATA_FINGERPRINT = "bb06565627330e43756d56c2783ee19c3cefbcbe4b8dbb2ea2b67ef1eb969970"
# These digests are used only after evaluation. They contain no weights or scores.
REFERENCE_DIGESTS = {
    "main": "2723bcb0be36d7ff49791eb810a2f006fb040f4c5006423a498bad3323629146",
    "followup": "c5e8e38eb9f815a3c1bac5193b34366e850d329e424e9e1112d86634b3566349",
    "bilinear": "c4a550a7799c30770518b35896f81dd9f34982e8721af3b37383a6a84b25cfa9",
}
MODELS_BY_GROUP = {
    "main": MODELS,
    "followup": (*CONTROLS, *FOLLOWUP_VARIANTS),
    "bilinear": BILINEAR_VARIANTS,
}


def result_digest(training, report):
    """Compare numerical measurements independently of paths and runtime metadata."""
    histories = []
    for record in sorted(training, key=lambda item: (item["seed"], item["model"])):
        history = {key: record[key] for key in ("seed", "model", "parameters", "ffn_weights")}
        history["epochs"] = [
            {key: epoch[key] for key in ("epoch", "train", "val")}
            for epoch in record["history"]
        ]
        histories.append(history)
    fields = ("per_seed", "mean", "test_tokens_per_record", "validation_tokens_per_record", "c_scale_by_layer")
    measurements = {
        "training": histories,
        "final": {key: report[key] for key in fields if key in report},
    }
    encoded = json.dumps(measurements, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def verify_results(output_dir):
    passed = True
    for group, expected in REFERENCE_DIGESTS.items():
        folder = output_dir / group
        report_path = folder / ("summary.json" if group == "main" else "validation.json")
        try:
            report = read_json(report_path)
            training = read_json(folder / "training.json")
        except FileNotFoundError as exc:
            print(f"[{group}] 완료된 결과를 찾을 수 없습니다: {exc.filename}")
            passed = False
            continue
        matched = result_digest(training, report) == expected
        averages = ", ".join(f"{model} {report['mean'][model]:.5f}" for model in MODELS_BY_GROUP[group])
        print(f"[{group}] {'기준값 일치' if matched else '기준값과 다름'} | 평균 손실(nat/토큰): {averages}")
        print(f"  {folder / ('report.md' if group == 'main' else 'validation.md')}")
        passed = passed and matched
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description="공식 KorQuAD 1.0으로 FFN 실험 전체를 재현하고 결과를 대조합니다.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="공식 원본 및 전처리 자료 저장 위치")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/reproduction"), help="세 실험의 공통 결과 폴더")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--verify-only", action="store_true", help="지정한 결과 폴더에서 수치만 대조")
    args = parser.parse_args(argv)
    if not args.verify_only:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        meta = prepare_data(args.data_dir)
        if meta["fingerprint"] != DATA_FINGERPRINT:
            parser.exit(2, "원본 데이터가 기준 실험과 다릅니다. 공식 KorQuAD 1.0 Train 및 Dev를 확인하세요.\n")
        options = ["--data-dir", str(args.data_dir), "--device", args.device]
        for group in REFERENCE_DIGESTS:
            stage = "run" if group == "main" else group
            command = [stage, *options, "--run-dir", str(args.output_dir / group)]
            if group == "followup":
                command.extend(["--baseline-dir", str(args.output_dir / "main")])
            run_stage(command)
        print(f"논문의 표 1–7: {write_paper_tables(args.output_dir, meta)}")
    return 0 if verify_results(args.output_dir) else 1


if __name__ == "__main__":
    raise SystemExit(main())
