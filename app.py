import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "student_risk_model.joblib"

st.set_page_config(page_title="Öğrenci Akademik Risk Tahmini", layout="wide")
st.title("Öğrenci Akademik Risk Tahmini")
st.caption("Destekleyici karar sistemi — nihai akademik kararın yerini tutmaz.")

if not MODEL_PATH.exists():
    st.warning("Model henüz eğitilmedi. Terminalde `python scripts/generate_data.py && python train.py` çalıştırın.")
    st.stop()

model = joblib.load(MODEL_PATH)

with st.sidebar:
    st.header("Öğrenci profili")
    prior_gpa = st.slider("Önceki GPA", 1.0, 4.0, 2.8, 0.05)
    attendance = st.slider("Devam oranı (%)", 35.0, 100.0, 82.0, 1.0)
    study_hours = st.slider("Haftalık çalışma (saat)", 2.0, 40.0, 16.0, 1.0)
    assignments = st.slider("Ödev tamamlama (%)", 25.0, 100.0, 78.0, 1.0)
    sleep_hours = st.slider("Günlük uyku (saat)", 4.0, 10.0, 7.0, 0.5)
    course_load = st.slider("Aktif ders sayısı", 3, 7, 5)
    internet_access = st.selectbox("İnternet erişimi", ["Yes", "No"])
    part_time_job = st.selectbox("Part-time çalışma", ["No", "Yes"])
    extracurricular = st.selectbox("Ders dışı etkinlik", ["Yes", "No"])
    family_support = st.selectbox("Aile desteği", ["Low", "Medium", "High"])

student = pd.DataFrame(
    [{
        "prior_gpa": prior_gpa,
        "attendance": attendance,
        "study_hours": study_hours,
        "assignment_completion": assignments,
        "sleep_hours": sleep_hours,
        "course_load": course_load,
        "internet_access": internet_access,
        "part_time_job": part_time_job,
        "extracurricular": extracurricular,
        "family_support": family_support,
    }]
)

probability = float(model.predict_proba(student)[0, 1])
risk = probability >= 0.5

left, right = st.columns([1, 2])
with left:
    st.metric("Akademik risk olasılığı", f"{probability:.1%}")
    st.progress(probability)
    if risk:
        st.error("Yüksek risk")
    else:
        st.success("Düşük risk")

with right:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#d97706" if risk else "#059669"},
                "steps": [
                    {"range": [0, 50], "color": "#d1fae5"},
                    {"range": [50, 100], "color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": "red", "width": 4}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(height=300, margin={"l": 20, "r": 20, "t": 30, "b": 20})
    st.plotly_chart(fig, use_container_width=True)

st.subheader("Önerilen destek adımları")
actions = []
if attendance < 80:
    actions.append("Devamsızlık nedenlerini görüşmek ve takip planı oluşturmak")
if study_hours < 12:
    actions.append("Haftalık çalışma planı ve akademik mentorluk atamak")
if assignments < 80:
    actions.append("Eksik ödevleri tespit etmek ve kısa vadeli tamamlatma hedefi koymak")
if prior_gpa < 2.5:
    actions.append("Temel derslerde destek/tekrar oturumları düzenlemek")
if not actions:
    actions.append("Mevcut performansı korumak için düzenli ilerleme kontrolü yapmak")
for action in actions:
    st.write(f"- {action}")

metrics_path = ROOT / "reports" / "metrics.json"
if metrics_path.exists():
    st.subheader("Model performansı")
    metrics = json.loads(metrics_path.read_text(encoding="utf8"))
    st.dataframe(pd.DataFrame([metrics]), use_container_width=True)
