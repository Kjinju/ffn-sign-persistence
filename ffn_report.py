"""Final paired-seed report for the fixed-width FFN experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path
from uuid import uuid4


SEEDS = (11, 22, 33)
MODELS = ("A", "B", "C")
SCALE_CATEGORIES = ("1/4", "1/2", "3/4", "1", "zero")
LOSS_COLUMNS = (*MODELS, "B-A", "C-B", "C-A")


def _scale_rows(seed, counts, tokens):
    if not isinstance(counts, (list, tuple)) or len(counts) != 4:
        raise ValueError(f"Seed {seed}: expected four layers of scale_counts")
    denominator = tokens * 96
    rows = []
    for layer, values in enumerate(counts, 1):
        if (
            not isinstance(values, (list, tuple))
            or len(values) != len(SCALE_CATEGORIES)
            or any(type(value) is not int or value < 0 for value in values)
            or sum(values) != denominator
        ):
            raise ValueError(
                f"Seed {seed}, layer {layer}: expected five nonnegative integer counts "
                f"totaling {denominator} valid coordinates"
            )
        rows.append({
            "seed": seed,
            "layer": layer,
            "valid_coordinates": denominator,
            "counts": dict(zip(SCALE_CATEGORIES, values)),
            "fractions": {
                name: value / denominator for name, value in zip(SCALE_CATEGORIES, values)
            },
        })
    return rows


def build_report(results) -> dict:
    """Summarize nine test records with seed, model, test_loss and test_tokens.

    Each C record also carries scale_counts[layer][category]. Within a layer
    category order is 1/4, 1/2, 3/4, 1, zero. Only valid positions contribute.
    """
    records = {}
    test_tokens = None
    for item in results:
        seed, model = item["seed"], item["model"]
        if seed not in SEEDS or model not in MODELS or (seed, model) in records:
            raise ValueError(f"Unexpected or duplicate test record: seed {seed}, model {model}")
        loss, tokens = item["test_loss"], item["test_tokens"]
        if not math.isfinite(loss) or loss < 0:
            raise ValueError(f"Seed {seed}, model {model}: invalid test loss {loss}")
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f"Seed {seed}, model {model}: invalid test token count {tokens}")
        if test_tokens is not None and test_tokens != tokens:
            raise ValueError("All nine test records must use the same number of valid tokens")
        records[seed, model] = item
        test_tokens = tokens
    missing = [(s, m) for s in SEEDS for m in MODELS if (s, m) not in records]
    if missing:
        raise ValueError(f"Missing test records: {missing}")

    rows, scale_rows = [], []
    for seed in SEEDS:
        a, b, c = (float(records[seed, m]["test_loss"]) for m in MODELS)
        rows.append({
            "seed": seed, "A": a, "B": b, "C": c,
            "B-A": b - a, "C-B": c - b, "C-A": c - a,
        })
        scale_rows.extend(_scale_rows(seed, records[seed, "C"]["scale_counts"], test_tokens))
    mean = {key: math.fsum(row[key] for row in rows) / len(SEEDS) for key in LOSS_COLUMNS}

    lower = [row["seed"] for row in rows if row["C-B"] < 0]
    equal = [row["seed"] for row in rows if row["C-B"] == 0]
    higher = [row["seed"] for row in rows if row["C-B"] > 0]
    if len(lower) == len(SEEDS):
        comparison = "세 시드 모두에서 C의 시험 손실이 B보다 낮았다."
    else:
        comparison = (
            f"C의 시험 손실이 B보다 낮은 시드는 {len(lower)}개, "
            f"같은 시드는 {len(equal)}개, 높은 시드는 {len(higher)}개다."
        )
    interpretation = [comparison]
    if mean["A"] < mean["C"] < mean["B"]:
        interpretation.append(
            "평균 손실은 A < C < B 순이다. 부호 유지 규칙을 적용한 C가 "
            "고정 폭 GELU 모델 B와 확장형 모델 A 사이의 손실 격차를 일부 줄였다."
        )
    return {
        "test_tokens_per_record": test_tokens,
        "loss_unit": "nats_per_valid_target",
        "per_seed": rows,
        "mean": mean,
        "c_vs_b_seeds": {"lower": lower, "equal": equal, "higher": higher},
        "interpretation_ko": interpretation,
        "c_scale_by_layer": scale_rows,
    }


def _markdown(summary):
    tokens = summary["test_tokens_per_record"]
    lines = [
        "# FFN 부호 유지 실험 결과",
        "",
        f"각 시드의 3에포크 체크포인트로 동일한 시험 정답 토큰 {tokens:,}개를 평가했다. "
        "손실은 PAD를 제외한 정답 토큰당 평균 음의 로그확률(nat)이다.",
        "",
        "## 시드별 시험 손실",
        "",
        "| 초기 난수 | A 시험 손실 | B 시험 손실 | C 시험 손실 | B−A | C−B | C−A |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [*summary["per_seed"], {"seed": "평균", **summary["mean"]}]:
        values = [f"{row[key]:.9g}" for key in LOSS_COLUMNS]
        lines.append(f"| {row['seed']} | " + " | ".join(values) + " |")
    lines.extend([
        "",
        "B−A는 GELU의 중간 폭을 384에서 96으로 줄인 효과, "
        "C−B는 폭 96에서 GELU를 부호 유지 규칙으로 바꾼 효과, "
        "C−A는 확장형 FFN 전체를 교체한 효과다. 음수는 교체 후 손실이 낮아졌음을 뜻한다.",
        "",
        " ".join(summary["interpretation_ko"]),
        "",
        "해석 범위는 이 세 초기화와 공통 어휘표를 사용한 한국어 다음 문자 예측이다.",
        "",
        "## C의 층별 배율 사용 비율",
        "",
        "각 행의 분모는 해당 시드와 층에서 유효 정답 위치 수에 중간 좌표 수 96을 곱한 값이다. "
        "‘최종합 0’은 해당 좌표의 마지막 누적합이 정확히 0인 경우다.",
        "",
        "| 초기 난수 | 층 | 유효 좌표 수 | ¼ | ½ | ¾ | 1 | 최종합 0 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["c_scale_by_layer"]:
        pct = [f"{row['fractions'][key]:.5%}" for key in SCALE_CATEGORIES]
        prefix = f"| {row['seed']} | {row['layer']} | {row['valid_coordinates']:,} | "
        lines.append(prefix + " | ".join(pct) + " |")
    return "\n".join(lines) + "\n"


def _write_text(path, content):
    # Render before replacing a prior report so an interruption cannot truncate it.
    tmp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    tmp = tmp_path.open("x", encoding="utf-8")
    try:
        with tmp:
            tmp.write(content)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def write_report(results, output_dir) -> None:
    """Write report.md and summary.json in the supplied directory."""
    summary = build_report(results)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    _write_text(output_dir / "summary.json", json_text + "\n")
    _write_text(output_dir / "report.md", _markdown(summary))


FOLLOWUP_LABELS = {
    "B": "B (GELU)", "C": "C (부호 유지)",
    "depth": "부호 반전 깊이", "negative": "음수만 감쇠",
}
FOLLOWUP_PAIRS = (
    ("depth", "B"), ("depth", "C"), ("negative", "B"), ("negative", "C"),
)
BILINEAR_LABELS = {
    "bilinear": "곱셈형 기본", "bilinear_transfer": "전달", "bilinear_shuffled": "길이를 섞은 전달",
}
BILINEAR_COMPARISONS = {
    "primary": ("bilinear_transfer", "bilinear", "주 비교"),
    "mechanism": ("bilinear_transfer", "bilinear_shuffled", "길이와 좌표의 대응 효과"),
    "auxiliary": ("bilinear_shuffled", "bilinear", "보조 비교"),
}


def _final_validation_loss(record, expected_tokens):
    history = record["history"]
    if record["epoch"] != 3 or [row["epoch"] for row in history] != [1, 2, 3]:
        raise ValueError("Follow-up results require completed epochs 1, 2, and 3")
    for row in history:
        for split in ("train", "val"):
            metrics = row[split]
            loss, tokens = metrics["loss"], metrics["tokens"]
            if type(loss) not in (float, int) or not math.isfinite(loss) or loss < 0:
                raise ValueError(f"Invalid {split} loss in epoch {row['epoch']}")
            if type(tokens) is not int or tokens <= 0:
                raise ValueError(f"Invalid {split} token count in epoch {row['epoch']}")
            if split == "val" and tokens != expected_tokens:
                raise ValueError(f"Expected {expected_tokens} validation tokens, observed {tokens}")
    return float(history[-1]["val"]["loss"])


def _validation_summary(records, expected_tokens, models, pairs):
    if type(expected_tokens) is not int or expected_tokens <= 0:
        raise ValueError("expected_tokens must be a positive validation token count")
    losses = {}
    for record in records:
        seed, model = record["seed"], record["model"]
        if seed not in SEEDS or model not in models or (seed, model) in losses:
            raise ValueError(f"Unexpected or duplicate validation record: seed {seed}, model {model}")
        losses[seed, model] = _final_validation_loss(record, expected_tokens)
    missing = [(s, m) for s in SEEDS for m in models if (s, m) not in losses]
    if missing:
        raise ValueError(f"Missing validation records: {missing}")

    rows = []
    for seed in SEEDS:
        row = {"seed": seed, **{m: losses[seed, m] for m in models}}
        for candidate, baseline in pairs:
            row[f"{candidate}-{baseline}"] = row[candidate] - row[baseline]
        rows.append(row)
    delta_keys = [f"{candidate}-{baseline}" for candidate, baseline in pairs]
    mean = {
        k: math.fsum(row[k] for row in rows) / len(rows)
        for k in [*models, *delta_keys]
    }
    directions = {
        k: {
            "lower": [r["seed"] for r in rows if r[k] < 0],
            "equal": [r["seed"] for r in rows if r[k] == 0],
            "higher": [r["seed"] for r in rows if r[k] > 0],
        }
        for k in delta_keys
    }
    return {
        "split": "val", "epoch": 3, "validation_tokens_per_record": expected_tokens,
        "loss_unit": "nats_per_valid_target",
        "per_seed": rows, "mean": mean, "directions": directions,
    }


def _score_table(rows, labels):
    lines = [
        "| 초기 난수 | " + " | ".join(labels.values()) + " |",
        "|---|" + "---:|" * len(labels),
    ]
    for row in rows:
        values = [f"{row[key]:.9g}" for key in labels]
        lines.append(f"| {row['seed']} | " + " | ".join(values) + " |")
    return lines


def _validation_markdown(summary, title, model_labels, deltas):
    rows = [*summary["per_seed"], {"seed": "평균", **summary["mean"]}]
    lines = [
        "# " + title,
        "",
        f"3번째 에포크를 마친 모델마다 같은 검증 정답 {summary['validation_tokens_per_record']:,}개를 사용했다. "
        "손실 단위는 PAD를 제외한 정답 토큰당 평균 음의 로그확률(nat)이다.",
        "",
        "## 모델별 검증 손실",
        "",
        *_score_table(rows, model_labels),
        "",
        "## 같은 시드에서의 손실 차이",
        "",
        "차이가 음수이면 해당 후보의 검증 손실이 비교 모델보다 낮다. 평균 행은 세 시드의 산술평균이다.",
        "",
        *_score_table(rows, deltas),
        "",
        "| 비교 | 후보 손실이 낮은 시드 | 같은 시드 | 높은 시드 |",
        "|---|---|---|---|",
    ]
    for key, label in deltas.items():
        by_direction = summary["directions"][key]
        seed_lists = [
            ", ".join(map(str, by_direction[d])) or "없음" for d in ("lower", "equal", "higher")
        ]
        lines.append(f"| {label} | " + " | ".join(seed_lists) + " |")
    return "\n".join(lines) + "\n"


def _write_validation_report(output_dir, summary, title, models, deltas):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
    _write_text(output_dir / "validation.json", json_text + "\n")
    _write_text(output_dir / "validation.md", _validation_markdown(summary, title, models, deltas))


def write_followup_report(records, output_dir, *, expected_tokens) -> None:
    """Write validation.md and validation.json using epoch-three validation metrics."""
    summary = _validation_summary(records, expected_tokens, FOLLOWUP_LABELS, FOLLOWUP_PAIRS)
    deltas = {f"{c}-{b}": f"{FOLLOWUP_LABELS[c]} − {b}" for c, b in FOLLOWUP_PAIRS}
    _write_validation_report(output_dir, summary, "FFN 후속 후보의 검증 손실", FOLLOWUP_LABELS, deltas)


def write_bilinear_report(records, output_dir, *, expected_tokens) -> None:
    """Write three paired epoch-three comparisons for the bilinear transfer experiment."""
    pairs = [(a, b) for a, b, _ in BILINEAR_COMPARISONS.values()]
    summary = _validation_summary(records, expected_tokens, BILINEAR_LABELS, pairs)
    summary["model_labels"] = BILINEAR_LABELS
    deltas, roles = {}, {}
    for role, (candidate, baseline, description) in BILINEAR_COMPARISONS.items():
        key = f"{candidate}-{baseline}"
        roles[role] = key
        deltas[key] = f"{BILINEAR_LABELS[candidate]} − {BILINEAR_LABELS[baseline]} ({description})"
    summary["comparison_roles"] = roles
    _write_validation_report(output_dir, summary, "곱셈형 FFN 전달 실험의 검증 손실", BILINEAR_LABELS, deltas)
