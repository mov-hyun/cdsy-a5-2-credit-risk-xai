"""랜덤 포레스트의 연체 판정을 설명하고 군집별 대표 사례를 시각화한다."""

import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from risk_model import FEATURES, RESULTS, SEED, THRESHOLD, fit_forest, load_data


def explain_customers(model, customers):
    """학습 파이프라인과 고객 표를 받아 원본 6열 기준 (고객 수, 6) Explanation을 반환한다."""
    preprocessor, forest = model.steps[0][1], model.steps[1][1]
    values = preprocessor.transform(customers)
    explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
    positive = forest.classes_.tolist().index(1)
    explanation = explainer(values)[:, :, positive]

    # 연체 횟수와 그 원-핫 열들은 같은 질문에 답한다. 부호를 보존해 고객별로 먼저 더한다.
    names = preprocessor.get_feature_names_out()
    grouped = np.zeros((len(customers), len(FEATURES)))
    for i, name in enumerate(names):
        source = "overdue_count_6m" if name.startswith("overdue_band_") else name
        grouped[:, FEATURES.index(source)] += explanation.values[:, i]
    np.testing.assert_allclose(explanation.base_values + grouped.sum(axis=1),
                               model.predict_proba(customers)[:, positive], atol=1e-9, rtol=0)
    return shap.Explanation(values=grouped, base_values=explanation.base_values,
                            data=customers[FEATURES].to_numpy(), feature_names=FEATURES)


def representatives(members, probabilities):
    """행 번호로 정렬 가능한 소속 표와 확률 Series에서 군집·판정당 대표 고객 한 행을 반환한다."""
    choices = members.loc[probabilities.index].copy()
    choices["probability"] = probabilities
    choices["decision"] = np.where(probabilities >= THRESHOLD, "declined", "approved")
    choices = choices.rename_axis("source_row").reset_index()
    return (choices.sort_values(["distance", "source_row"])
            .drop_duplicates(["cluster", "decision"]).sort_values(["cluster", "decision"]))


def save_figure(path):
    fig = plt.gcf()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_case_html(cases, out):
    """선정된 사례의 Waterfall PNG를 하나의 오프라인 HTML에 담는다."""
    cards = []
    for case in cases.itertuples():
        decision = "승인" if case.decision == "approved" else "거절"
        title = f"C{case.cluster} · 고객 {case.source_row} · {decision} · 연체 확률 {case.probability:.2%}"
        png = out / f"waterfall_c{case.cluster}_{case.decision}.png"
        encoded = base64.b64encode(png.read_bytes()).decode("ascii")
        cards.append(f'<details><summary>{title}</summary>'
                     f'<img alt="{title}의 변수별 기여도" src="data:image/png;base64,{encoded}"></details>')
    document = """<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>고객별 연체 예측 근거</title>
<style>
body{font:1rem/1.6 system-ui,sans-serif;max-width:50rem;margin:2rem auto;padding:0 1rem;color:#172a38}
summary{cursor:pointer;font-weight:600;padding:.75rem 0}details{border-bottom:1px solid #ccd6dc}
img{max-width:100%;height:auto}
</style><main><h1>고객별 연체 예측 근거</h1>
<p>고객을 선택해 판정 근거를 펼쳐 보세요. 빨간 막대는 연체 예측을 높인 변수, 파란 막대는 낮춘 변수입니다.
막대의 0.10은 연체 예측 확률의 10%p에 해당합니다.</p>"""
    (out / "shap_cases.html").write_text(document + "\n".join(cards) + "</main></html>\n", encoding="utf-8")


def run_shap(data, output=RESULTS):
    """원본 고객 표와 군집 산출물로 시험 고객을 설명하고 그림·표를 저장한 뒤 요약 사전을 반환한다."""
    members_path = output / "members.csv"
    if not members_path.is_file():
        raise FileNotFoundError("먼저 python analysis_clustering.py 를 실행하세요.")
    members = pd.read_csv(members_path, index_col="source_row")
    model, test = fit_forest(data)
    explanation = explain_customers(model, test)
    contributions = pd.DataFrame(explanation.values, index=test.index, columns=FEATURES)
    probabilities = pd.Series(model.predict_proba(test)[:, 1], index=test.index)
    cases = representatives(members, probabilities)
    importance = contributions.abs().mean().sort_values(ascending=False)
    # 중요도 상위 두 변수에 신용 관리에서 해석할 변수를 하나 더한다.
    selected = importance.index[:2].tolist()
    selected.append(next(f for f in ("debt_ratio", "overdue_count_6m", "annual_income") if f not in selected))
    base = explanation.base_values
    error = np.abs(base + contributions.sum(axis=1) - probabilities)
    report = {
        "test_size": len(test), "threshold": THRESHOLD, "base_value": float(base[0]),
        "declined": int((probabilities >= THRESHOLD).sum()),
        "max_additivity_error": float(error.max()),
        "importance": importance.to_dict(), "dependence_features": selected,
    }
    # 시험 표본 전체를 설명한다. 무작위성은 그림의 점 겹침을 완화하는 배치에만 쓰인다.
    np.random.seed(SEED)
    with TemporaryDirectory(dir=output) as tmp:
        out = Path(tmp)
        shap.plots.beeswarm(explanation, show=False, plot_size=(8, 4.5), alpha=0.75)
        plt.xlabel("SHAP contribution to overdue probability")
        save_figure(out / "shap_summary.png")
        for feature in selected:
            shap.plots.scatter(explanation[:, feature], alpha=0.45, dot_size=12, show=False,
                               ylabel="Contribution to overdue probability", title=feature)
            save_figure(out / f"dependence_{feature}.png")
        for case in cases.itertuples():
            pos = test.index.get_loc(case.source_row)
            shap.plots.waterfall(explanation[pos], show=False)
            plt.title(f"C{case.cluster}  |  row {case.source_row}  |  {case.decision.title()}", pad=24)
            save_figure(out / f"waterfall_c{case.cluster}_{case.decision}.png")
        save_case_html(cases, out)

        details = pd.DataFrame({"cluster": members.loc[test.index, "cluster"],
                                "probability": probabilities, "base_value": base})
        details.join(contributions.add_prefix("shap_")).to_csv(out / "shap_values.csv", index_label="source_row")
        cases.to_csv(out / "representatives.csv", index=False)
        (out / "shap_report.json").write_text(json.dumps(report, indent=2) + "\n")
        for path in out.iterdir():
            path.replace(output / path.name)
    return report


if __name__ == "__main__":
    print(json.dumps(run_shap(load_data()), indent=2))
