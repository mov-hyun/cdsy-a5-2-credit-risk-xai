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
    """원본 여섯 변수의 SHAP 설명과 고객 행 번호별 연체 확률을 반환한다."""
    # 포레스트가 예측할 때 본 값과 같은 입력을 TreeExplainer에 전달한다.
    preprocessor, forest = model.steps[0][1], model.steps[1][1]
    values = preprocessor.transform(customers)
    explainer = shap.TreeExplainer(forest, feature_perturbation="tree_path_dependent")
    # 결과 축은 고객·변환된 변수·클래스 순이다. 마지막 축에서 연체(1)만 선택한다.
    positive = forest.classes_.tolist().index(1)
    explanation = explainer(values)[:, :, positive]

    # 연체 횟수와 그 원-핫 열들은 같은 질문에 답한다. 부호를 보존해 고객별로 먼저 더한다.
    names = preprocessor.get_feature_names_out()
    grouped = np.zeros((len(customers), len(FEATURES)))
    for i, name in enumerate(names):
        source = "overdue_count_6m" if name.startswith("overdue_band_") else name
        grouped[:, FEATURES.index(source)] += explanation.values[:, i]
    # 원본 변수별로 묶은 뒤에도 기준값과 기여도의 합이 각 고객의 실제 모델 출력과 일치해야 한다.
    probabilities = pd.Series(forest.predict_proba(values)[:, positive], index=customers.index)
    np.testing.assert_allclose(explanation.base_values + grouped.sum(axis=1),
                               probabilities, atol=1e-9, rtol=0)
    grouped_explanation = shap.Explanation(values=grouped, base_values=explanation.base_values,
                                           data=customers[FEATURES].to_numpy(), feature_names=FEATURES)
    return grouped_explanation, probabilities


def representatives(members, probabilities):
    """행 번호로 정렬 가능한 소속 표와 확률 Series에서 군집·판정당 대표 고객 한 행을 반환한다."""
    # 원본 행 번호로 시험 고객의 군집 정보를 찾아 예측 확률과 같은 순서로 맞춘다.
    choices = members.loc[probabilities.index].copy()
    choices["probability"] = probabilities
    choices["decision"] = np.where(probabilities >= THRESHOLD, "declined", "approved")
    choices = choices.rename_axis("source_row").reset_index()
    # 각 군집의 승인·거절 사례 중 중심에 가장 가까운 고객을 택한다. 거리 동점이면 작은 행 번호가 먼저 온다.
    return (choices.sort_values(["distance", "source_row"])
            .drop_duplicates(["cluster", "decision"]).sort_values(["cluster", "decision"]))


def save_figure(path):
    # 긴 변수 이름까지 PNG에 담고, 다음 고객의 그림과 겹치지 않도록 현재 그림을 닫는다.
    fig = plt.gcf()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_case_html(cases, out):
    """대표 고객의 Waterfall PNG를 Base64로 포함해 HTML 파일 하나로 열 수 있게 한다."""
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
    explanation, probabilities = explain_customers(model, test)
    contributions = pd.DataFrame(explanation.values, index=test.index, columns=FEATURES)
    cases = representatives(members, probabilities)
    # 고객마다 기여 방향이 달라도 중요도가 상쇄되지 않도록 절댓값을 먼저 구한 뒤 평균을 낸다.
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
        # 전체 해석에서는 고객별 점의 색으로 원래 입력값을, 가로 위치로 예측을 움직인 방향과 크기를 보여준다.
        shap.plots.beeswarm(explanation, show=False, plot_size=(8, 4.5), alpha=0.75)
        plt.xlabel("SHAP contribution to overdue probability")
        save_figure(out / "shap_summary.png")
        # 의존도 그림은 같은 고객의 원본 변수 값과 그 변수가 만든 기여도를 한 쌍으로 그린다.
        for feature in selected:
            shap.plots.scatter(explanation[:, feature], alpha=0.45, dot_size=12, show=False,
                               ylabel="Contribution to overdue probability", title=feature)
            save_figure(out / f"dependence_{feature}.png")
        for case in cases.itertuples():
            # 대표 고객 한 명의 여섯 기여도가 기준값에서 최종 확률까지 어떻게 더해지는지 보여준다.
            pos = test.index.get_loc(case.source_row)
            shap.plots.waterfall(explanation[pos], show=False)
            plt.title(f"C{case.cluster}  |  row {case.source_row}  |  {case.decision.title()}", pad=24)
            save_figure(out / f"waterfall_c{case.cluster}_{case.decision}.png")
        save_case_html(cases, out)

        # 원본 행 번호를 보존해 보고서의 사례를 고객별 기여도 표에서 다시 찾을 수 있게 한다.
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
