import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import platform

# =========================
# 모델 & 스케일러 로드 (joblib 방식)
# =========================
model = joblib.load("lung_model.pkl")
scaler = joblib.load("lung_scaler.pkl")

# =========================
# 한글 폰트 설정
# =========================
if platform.system() == 'Windows':
    plt.rc('font', family='Malgun Gothic')
elif platform.system() == 'Darwin':
    plt.rc('font', family='AppleGothic')
else:
    plt.rc('font', family='NanumGothic')

plt.rcParams['axes.unicode_minus'] = False

# =========================
# 데이터 로드
# =========================
df = pd.read_csv("lung_cancer_examples.csv")  # 컬럼: 나이, 흡연, 환경지수, cluster

# =========================
# UI
# =========================
st.title("폐암 위험 군집 예측 시스템")

age = st.number_input("나이 입력", 0.0, 100.0, 40.0)
smoke = st.number_input("흡연량 입력", 0.0, 50.0, 10.0)
area = st.number_input("환경지수 입력", 1.0, 10.0, 5.0)

# =========================
# 예측
# =========================
if st.button("군집 예측"):

    # 입력 데이터
    new_patient = pd.DataFrame(
        [[age, smoke, area]],
        columns=['나이', '흡연', '환경지수']
    )

    # 스케일링
    new_patient_scaled = scaler.transform(new_patient)

    # 예측
    pred_cluster = model.predict(new_patient_scaled)

    st.success(f"이 환자는 {pred_cluster[0]}번 군집입니다.")

    # =========================
    # 시각화
    # =========================
    fig, ax = plt.subplots(figsize=(8, 6))

    # 기존 데이터
    ax.scatter(
        df['흡연'],
        df['환경지수'],
        c=df['cluster'],
        cmap='viridis',
        alpha=0.6
    )

    # 새 환자 표시
    ax.scatter(
        smoke,
        area,
        c='black',
        s=300,
        marker='X',
        label='새 환자'
    )

    ax.set_xlabel("흡연")
    ax.set_ylabel("환경지수")
    ax.set_title("환자 군집 분포")
    ax.legend()

    st.pyplot(fig)