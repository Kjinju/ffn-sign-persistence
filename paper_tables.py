"""Render the seven manuscript tables from one completed reproduction."""

from collections import Counter
from statistics import mean

from experiment import atomic_output, read_json
from ffn_report import LOSS_COLUMNS, SCALE_CATEGORIES


def markdown_table(title, header, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([
        "## " + title, "", line(header), line(["---"] + ["---:"] * (len(header) - 1)),
        *(line(row) for row in rows),
    ])


def loss_rows(report, keys):
    rows = []
    for row in [*report["per_seed"], {"seed": "평균", **report["mean"]}]:
        values = [f"{row[key]:+.5f}".replace("-", "−") if "-" in key else f"{row[key]:.5f}" for key in keys]
        rows.append([row["seed"], *values])
    return rows


def write_paper_tables(output_dir, metadata):
    main = output_dir / "main"
    plan = read_json(main / "plan.json")
    train = read_json(main / "training.json")
    test = read_json(main / "summary.json")
    followup = read_json(output_dir / "followup" / "validation.json")
    bilinear = read_json(output_dir / "bilinear" / "validation.json")
    by_model = {model: [run for run in train if run["model"] == model] for model in plan["models"]}

    architectures = []
    labels = {"A": "확장형 GELU", "B": "고정 폭 GELU", "C": "고정 폭 부호 유지"}
    for model, runs in by_model.items():
        weights = runs[0]["ffn_weights"]
        widths = f"{plan['width']} → {plan['ffn_widths'][model]} → {plan['width']}"
        architectures.append([
            f"{model} {labels[model]}", widths, f"{weights // plan['layers']:,}",
            f"{weights:,}", f"{runs[0]['parameters']:,}",
        ])

    corpus = []
    for split, label in (("train", "학습"), ("val", "내부 검증"), ("test", "시험")):
        size = metadata["splits"][split]
        corpus.append([label, *(f"{size[key]:,}" for key in ("titles", "paragraphs", "windows", "targets"))])

    epochs = []
    for index in range(plan["epochs"]):
        losses = {m: mean(run["history"][index]["val"]["loss"] for run in runs) for m, runs in by_model.items()}
        gap = f"{losses['C'] - losses['B']:+.5f}".replace("-", "−")
        epochs.append([index + 1, *(f"{losses[m]:.5f}" for m in plan["models"]), gap])

    counts_by_layer = [Counter() for _ in range(plan["layers"])]
    for row in test["c_scale_by_layer"]:
        counts_by_layer[row["layer"] - 1].update(row["counts"])
    all_counts = sum(counts_by_layer, Counter())
    scales = []
    for label, counts in zip(("첫째", "둘째", "셋째", "넷째", "전체"), [*counts_by_layer, all_counts]):
        denominator = sum(counts.values())
        shares = [f"{100 * counts[key] / denominator:.2f}" for key in SCALE_CATEGORIES[:-1]]
        scales.append([label, *shares, counts["zero"]])

    tables = [
        "# FFN 실험 결과\n\n손실 단위는 nat/토큰이다. 표 3은 시험, 표 4·6·7은 내부 검증 자료에서 측정했다. "
        "표 5의 배율별 값은 시험 자료에서의 비율(%)이고, 최종합이 0인 경우는 횟수(건)다.",
        markdown_table("표 1. 세 FFN 모델의 중간층 폭과 학습 파라미터 수",
                       ["모델 및 활성화", "입력 → 중간 → 출력", "블록당 FFN", f"{plan['layers']}개 블록 FFN", "전체 모델"], architectures),
        markdown_table("표 2. 중복 문단 제거 후 학습·검증·시험 자료의 규모",
                       ["분할", "제목", "문단", "입력 창", "유효 정답 토큰"], corpus),
        markdown_table("표 3. 세 FFN 모델의 초기화별 시험 손실과 모델 간 차이",
                       ["초기화", "A", "B", "C", "B − A", "C − B", "C − A"], loss_rows(test, LOSS_COLUMNS)),
        markdown_table("표 4. 학습 에포크에 따른 세 FFN 모델의 내부 검증 손실",
                       ["학습 에포크", "A", "B", "C", "C − B"], epochs),
        markdown_table("표 5. 고정 폭 부호 유지 모델(C)의 층별 활성화 배율 분포",
                       ["층", "¼", "½", "¾", "1", "최종합 0(건)"], scales),
        markdown_table("표 6. 고정 폭 GELU와 세 가지 직접 감쇠 규칙의 내부 검증 손실",
                       ["초기화", "B", "C", "반전 깊이", "음수만 감쇠"], loss_rows(followup, ("B", "C", "depth", "negative"))),
        markdown_table("표 7. 좌표 간 값 전달 방식에 따른 곱셈형 FFN의 내부 검증 손실",
                       ["초기화", "곱셈형 기본", "전달", "길이 재배열 후 전달"],
                       loss_rows(bilinear, ("bilinear", "bilinear_transfer", "bilinear_shuffled"))),
    ]
    path = output_dir / "paper-tables.md"
    with atomic_output(path) as tmp:
        tmp.write_text("\n\n".join(tables) + "\n", encoding="utf-8")
    return path
