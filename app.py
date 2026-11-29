import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="2227번 버스 승차 수요 예측", page_icon="🚌", layout="centered")

st.title("🚌 2227번 버스 승차 수요 예측")
st.caption("Orange3에서 내보낸 예측 결과를 이용해 정류장별 16시 승차 인원을 확인하는 앱")

st.info(
    "이 앱은 Orange3의 학습 모델 자체를 실행하는 앱이 아니라, "
    "Orange3에서 이미 계산해 내보낸 16시 예측 결과(.tab)를 조회합니다. "
    "현재 데이터는 16시만 포함합니다."
)

uploaded_file = st.file_uploader("Orange3에서 내보낸 .tab 파일을 업로드하세요", type=["tab", "tsv", "txt"])

if uploaded_file is None:
    st.warning("먼저 Orange3에서 내보낸 .tab 파일을 업로드해 주세요.")
    st.markdown(
        """
        **파일 준비 방법**
        1. Orange3에서 예측 결과가 포함된 Data Table을 저장/내보내기 합니다.
        2. `.tab` 파일을 선택해 업로드합니다.
        3. 아래에서 정류장을 선택하면 예측값을 확인할 수 있습니다.
        """
    )
    st.stop()

try:
    # Orange .tab exports commonly contain: header, variable types, variable roles
    df = pd.read_csv(uploaded_file, sep="\t", skiprows=[1, 2])
except Exception:
    uploaded_file.seek(0)
    df = pd.read_csv(uploaded_file, sep="\t")

required = ["역명", "Neural Network"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f"파일에서 필요한 열을 찾지 못했습니다: {', '.join(missing)}")
    st.write("파일에 포함된 열:", list(df.columns))
    st.stop()

# Convert numeric fields, where available
for col in ["Neural Network", "16시승차총승객수", "Neural Network (error)", "표준버스정류장ID", "버스정류장ARS번호"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["역명", "Neural Network"]).copy()
df["역명"] = df["역명"].astype(str)
df = df.sort_values("역명")

st.sidebar.header("정류장 선택")
stop_name = st.sidebar.selectbox("정류장", df["역명"].drop_duplicates().tolist())

selected = df[df["역명"] == stop_name]
if selected.empty:
    st.error("선택한 정류장의 결과를 찾을 수 없습니다.")
    st.stop()

row = selected.iloc[0]
pred = float(row["Neural Network"])
actual = float(row["16시승차총승객수"]) if "16시승차총승객수" in df.columns and pd.notna(row.get("16시승차총승객수")) else None
err = float(row["Neural Network (error)"]) if "Neural Network (error)" in df.columns and pd.notna(row.get("Neural Network (error)")) else (pred - actual if actual is not None else None)

st.subheader(stop_name)
if "버스정류장ARS번호" in df.columns and pd.notna(row.get("버스정류장ARS번호")):
    st.caption(f"정류장 ARS 번호: {int(row['버스정류장ARS번호'])}")
if "표준버스정류장ID" in df.columns and pd.notna(row.get("표준버스정류장ID")):
    st.caption(f"표준 버스 정류장 ID: {int(row['표준버스정류장ID'])}")

st.metric("Orange3 예측 승차 인원 (16시)", f"{pred:,.1f}명")

if actual is not None:
    col1, col2 = st.columns(2)
    col1.metric("파일에 기록된 실제 승차 인원", f"{actual:,.0f}명")
    col2.metric("예측 오차 (예측 - 실제)", f"{err:,.1f}명")

    st.markdown("#### 실제값과 예측값 비교")
    fig, ax = plt.subplots()
    ax.bar(["실제 승차 인원", "모델 예측"], [actual, pred])
    ax.set_ylabel("승차 인원")
    ax.set_title("16시 승차 인원 비교")
    ax.ticklabel_format(axis="y", style="plain")
    st.pyplot(fig)
    plt.close(fig)

st.markdown("#### 결과 해석")
st.write(
    f"Orange3 모델은 **{stop_name}** 정류장의 16시 승차 인원을 "
    f"**{pred:,.1f}명**으로 예측했습니다."
)

if actual is not None:
    st.write(f"파일에 기록된 실제 승차 인원은 {actual:,.0f}명입니다.")
    if abs(err) > max(actual * 0.5, 20):
        st.warning(
            "이 정류장의 예측 오차가 큰 편입니다. 이 값은 참고용 예측 결과이며, "
            "실제 혼잡도를 정확히 보장하지 않습니다."
        )
    else:
        st.caption("이 정류장의 예측값과 실제값을 비교해 참고할 수 있습니다.")

st.caption(
    "혼잡 단계는 현재 데이터에 차량 정원이나 실제 차량 내 승객 수가 없으므로 표시하지 않습니다. "
    "승차 인원만으로 차량 내부 혼잡도를 확정할 수 없습니다."
)

with st.expander("원본 데이터 일부 확인"):
    st.dataframe(df.head(20), use_container_width=True)
