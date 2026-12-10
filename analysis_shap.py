"""랜덤 포레스트의 연체 판정을 설명하고 군집별 대표 사례를 시각화한다."""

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
    """양성 클래스의 TreeSHAP 값을 원본 여섯 입력 기준으로 합산한다."""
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
    """군집·예측 판정별로 표준화 공간의 중심과 가장 가까운 시험 고객을 고른다."""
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


def run_shap(data, output=RESULTS):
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
