"""Streamlit에서 합성 고객의 연체 확률과 변수별 기여도를 확인한다."""

import pandas as pd
import streamlit as st

from analysis_shap import explain_customers
from risk_model import FEATURES, RESULTS, THRESHOLD, fit_forest, load_data

LABELS = {
    "age": "나이 (세)", "annual_income": "연 소득 (만원)", "spending_score": "소비 점수",
    "debt_ratio": "부채 비율 (0~1)", "credit_card_count": "보유 신용카드 (장)",
    "overdue_count_6m": "최근 6개월 연체 (회)",
}


@st.cache_resource
def dashboard_data():
    data = load_data()
    model, _ = fit_forest(data)
    examples = pd.read_csv(RESULTS / "representatives.csv")
    return model, data, examples


def main():
    st.set_page_config(page_title="신용위험 판정 해석", layout="centered")
    st.title("이 고객의 연체 위험을 어떻게 판단했을까?")
    st.write("합성 고객의 정보를 바꾸면 랜덤 포레스트의 연체 예측과 여섯 변수의 기여도가 함께 바뀝니다.")
    model, data, examples = dashboard_data()
    options = {}
    for case in examples.itertuples():
        decision = "승인" if case.decision == "approved" else "거절"
        options[f"C{case.cluster} · {decision} · 고객 {case.source_row}"] = case.source_row
    preset = st.selectbox("시작할 대표 고객", options)
    row_id = options[preset]
    row = data.loc[row_id]

    fields = {}
    columns = st.columns(2)
    for i, name in enumerate(FEATURES):
        unit = 0.01 if name == "debt_ratio" else 1
        dtype = type(unit)
        fields[name] = columns[i % 2].number_input(
            LABELS[name], min_value=dtype(data[name].min()), max_value=dtype(data[name].max()),
            value=dtype(row[name]), step=unit, key=f"{row_id}-{name}",
        )
    customer = pd.DataFrame([fields], columns=FEATURES)
    explanation = explain_customers(model, customer)
    probability = model.predict_proba(customer)[0, 1]
    left, right = st.columns(2)
    left.metric("모델의 연체 확률", f"{probability:.2%}")
    right.metric("과제 기준 판정", "거절" if probability >= THRESHOLD else "승인")
    st.caption("거절 경계는 50%입니다. 이 수치는 합성 데이터로 학습한 모델의 출력입니다.")

    st.subheader("어떤 변수가 판정을 움직였나")
    st.write(f"모델 기준값 {explanation.base_values[0]:.2%}에 아래 기여도를 더하면 "
             f"이 고객의 연체 확률 {probability:.2%}가 됩니다. 양수는 위험을 높이고 음수는 낮춥니다.")
    effects = pd.Series(explanation.values[0] * 100, index=FEATURES)
    effects = effects.reindex(effects.abs().sort_values(ascending=False).index)
    table = pd.DataFrame({"변수": [LABELS[name] for name in effects.index],
                          "입력값": [f"{fields[name]:,}" for name in effects.index],
                          "기여도 (%p)": [f"{v:+.2f}" for v in effects]})
    st.dataframe(table, hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
