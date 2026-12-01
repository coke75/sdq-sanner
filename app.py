import base64
import json
import pandas as pd
import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="SDQ 사진 자동채점기", layout="wide")
st.title("📋 한국어판 SDQ 검사지 사진 자동채점")
st.caption("검사지 사진을 찍거나 올리면 문항별 점수를 자동 인식하고, 아동·청소년용 / 부모용 기준에 맞춰 계산합니다.")

api_key = st.secrets.get("OPENAI_API_KEY", "")

with st.sidebar:
    st.header("검사지 유형 선택")
    form_type = st.radio(
        "양식 구분",
        ["SDQ-아동청소년", "SDQ-부모용"],
        help="해석표 기준에 따라 정상/경계선/위험군 판정 구간이 달라집니다."
    )
    st.divider()
    st.info("🔒 촬영·업로드된 이미지는 채점 직후 메모리에서만 처리되며 서버에 저장되지 않습니다. (가급적 이름·생년월일 등 인적사항은 가리고 촬영해 주세요.)")
    if st.button("🔄 새 검사지 채점 (초기화)", use_container_width=True):
        st.session_state.clear()
        st.rerun()

SCALES = {
    "사회지향행동": [1, 4, 9, 17, 20],
    "과잉행동": [2, 10, 15, 21, 25],
    "품행문제": [5, 7, 12, 18, 22],
    "정서증상": [3, 8, 13, 16, 24],
    "또래문제": [6, 11, 14, 19, 23],
}

REVERSE_DISPLAY_ITEMS = {7, 11, 14, 21, 25}

INTERPRETATION_RULES = {
    "SDQ-아동청소년": {
        "사회지향행동": {"normal": (6, 10), "borderline": (5, 5), "risk": (0, 4)},
        "과잉행동": {"normal": (0, 5), "borderline": (6, 6), "risk": (7, 10)},
        "품행문제": {"normal": (0, 3), "borderline": (4, 4), "risk": (5, 10)},
        "정서증상": {"normal": (0, 5), "borderline": (6, 6), "risk": (7, 10)},
        "또래문제": {"normal": (0, 3), "borderline": (4, 5), "risk": (6, 10)},
        "총난점": {"normal": (0, 15), "borderline": (16, 19), "risk": (20, 40)},
    },
    "SDQ-부모용": {
        "사회지향행동": {"normal": (6, 10), "borderline": (5, 5), "risk": (0, 4)},
        "과잉행동": {"normal": (0, 5), "borderline": (6, 6), "risk": (7, 10)},
        "품행문제": {"normal": (0, 2), "borderline": (3, 3), "risk": (4, 10)},
        "정서증상": {"normal": (0, 3), "borderline": (4, 4), "risk": (5, 10)},
        "또래문제": {"normal": (0, 2), "borderline": (3, 3), "risk": (4, 10)},
        "총난점": {"normal": (0, 13), "borderline": (14, 16), "risk": (17, 40)},
    },
}

def classify_score(score: int, rule: dict) -> str:
    n_min, n_max = rule["normal"]
    b_min, b_max = rule["borderline"]
    r_min, r_max = rule["risk"]
    if n_min <= score <= n_max:
        return "정상"
    elif b_min <= score <= b_max:
        return "경계선"
    elif r_min <= score <= r_max:
        return "위험군"
    return "확인필요"

def encode_image(uploaded_file) -> str:
    return base64.b64encode(uploaded_file.getvalue()).decode("utf-8")

def extract_answers_from_image(image_b64: str, key: str) -> dict:
    client = OpenAI(api_key=key)
    prompt = """
    이 이미지는 한국어판 강점·난점 설문지(SDQ) 25문항 검사지입니다.
    각 문항(1번~25번)에서 응답자가 표시(동그라미, 체크, 색칠 등)한 칸의 점수를 그대로 읽어주세요.

    중요 규칙:
    - 문항 1~6, 8~10, 12~13, 15~20, 22~24번은 왼쪽부터 0, 1, 2로 표기되어 있습니다.
    - 문항 7, 11, 14, 21, 25번은 양식에 이미 역채점(2, 1, 0)으로 적혀 있으므로, 표시된 칸에 적힌 숫자(2, 1, 0 중 하나)를 그대로 읽으세요.
    - 12~20번 문항처럼 여러 문항이 한 화면에 몰려 있는 경우도 문항 번호와 줄을 정확히 매칭해서 읽어주세요.
    - 판독이 불분명하거나 빈칸인 경우 null로 반환하세요.

    반드시 아래 JSON 형식으로만 응답하세요:
    {"answers": {"1": 0, "2": 1, ..., "25": 2}}
    """
    response = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            }
        ],
        temperature=0,
    )
    data = json.loads(response.choices[0].message.content)
    return {int(k): v for k, v in data.get("answers", {}).items()}

def calculate_sdq(scores_by_item: dict, selected_form: str):
    scale_scores = {
        scale: sum(scores_by_item.get(q, 0) for q in items)
        for scale, items in SCALES.items()
    }
    externalizing = scale_scores["과잉행동"] + scale_scores["품행문제"]
    internalizing = scale_scores["정서증상"] + scale_scores["또래문제"]
    total_difficulty = externalizing + internalizing
    prosocial = scale_scores["사회지향행동"]

    rules = INTERPRETATION_RULES[selected_form]
    interpretations = {
        scale: classify_score(val, rules[scale])
        for scale, val in scale_scores.items()
    }
    interpretations["총난점"] = classify_score(total_difficulty, rules["총난점"])

    if selected_form == "SDQ-아동청소년":
        alert_flag = (prosocial <= 4) or (total_difficulty >= 20)
        alert_text = "아동·청소년 기준(강점 0~4점 또는 난점 20점 이상) 해당"
    else:
        alert_flag = (prosocial <= 4) or (total_difficulty >= 17)
        alert_text = "부모용 기준(강점 0~4점 또는 난점 17점 이상) 해당"

    return {
        "scale_scores": scale_scores,
        "externalizing": externalizing,
        "internalizing": internalizing,
        "total_difficulty": total_difficulty,
        "interpretations": interpretations,
        "alert_flag": alert_flag,
        "alert_text": alert_text,
    }

tab1, tab2 = st.tabs(["📷 카메라로 바로 찍기", "🖼️ 갤러리에서 사진 올리기"])
with tab1:
    cam_file = st.camera_input("검사지 1~25번이 잘 보이게 촬영해 주세요")
with tab2:
    up_file = st.file_uploader("검사지 이미지 선택 (JPG, PNG)", type=["jpg", "jpeg", "png"])

target_file = cam_file or up_file

if target_file:
    st.image(target_file, caption="촬영/선택된 검사지", use_container_width=True)
    if st.button("🔍 사진 인식 및 자동 채점", type="primary", use_container_width=True):
        if not api_key:
            st.error("관리자 설정 오류: Streamlit Secrets에 OPENAI_API_KEY가 등록되지 않았습니다.")
        else:
            with st.spinner("검사지 체크 표시를 읽고 있습니다..."):
                try:
                    img_b64 = encode_image(target_file)
                    st.session_state["raw_scores"] = extract_answers_from_image(img_b64, api_key)
                except Exception as e:
                    st.error(f"인식 중 오류가 발생했습니다. 다시 촬영해 주세요. ({e})")

if "raw_scores" in st.session_state:
    st.subheader("1단계: 문항별 점수 확인 (잘못 읽힌 번호만 터치해서 수정)")
    st.caption("7, 11, 14, 21, 25번 문항은 검사지 표기(2, 1, 0) 기준으로 점수가 반영됩니다.")

    raw = st.session_state["raw_scores"]
    scale_lookup = {q: s for s, qs in SCALES.items() for q in qs}

    df_items = pd.DataFrame({
        "문항": list(range(1, 26)),
        "하위척도": [scale_lookup[i] for i in range(1, 26)],
        "양식표기": ["역채점(2-1-0)" if i in REVERSE_DISPLAY_ITEMS else "정채점(0-1-2)" for i in range(1, 26)],
        "인식점수": [int(raw.get(i)) if raw.get(i) in [0, 1, 2] else 0 for i in range(1, 26)],
    })

    edited_df = st.data_editor(
        df_items,
        column_config={
            "문항": st.column_config.NumberColumn(disabled=True),
            "하위척도": st.column_config.TextColumn(disabled=True),
            "양식표기": st.column_config.TextColumn(disabled=True),
            "인식점수": st.column_config.SelectboxColumn(options=[0, 1, 2]),
        },
        hide_index=True,
        use_container_width=True,
    )

    final_item_scores = dict(zip(edited_df["문항"], edited_df["인식점수"]))
    result = calculate_sdq(final_item_scores, form_type)

    st.subheader(f"2단계: 채점 및 해석 결과 ({form_type})")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("총난점 (40점 만점)", f"{result['total_difficulty']}점", result["interpretations"]["총난점"])
    c2.metric("외현화문제 (20점 만점)", f"{result['externalizing']}점", "과잉행동 + 품행문제")
    c3.metric("내면화문제 (20점 만점)", f"{result['internalizing']}점", "정서증상 + 또래문제")
    c4.metric("사회지향행동 (10점 만점)", f"{result['scale_scores']['사회지향행동']}점", result["interpretations"]["사회지향행동"])

    if result["alert_flag"]:
        st.warning(f"⚠️ {result['alert_text']}")
    else:
        st.info(f"ℹ️ {result['alert_text']}에 해당하지 않습니다.")

    summary_rows = [
        {"영역": "강점 (사회지향)", "하위척도": "사회지향행동", "문항": "1, 4, 9, 17, 20", "점수": f"{result['scale_scores']['사회지향행동']} / 10", "해석": result["interpretations"]["사회지향행동"]},
        {"영역": "외현화문제", "하위척도": "과잉행동", "문항": "2, 10, 15, 21, 25", "점수": f"{result['scale_scores']['과잉행동']} / 10", "해석": result["interpretations"]["과잉행동"]},
        {"영역": "외현화문제", "하위척도": "품행문제", "문항": "5, 7, 12, 18, 22", "점수": f"{result['scale_scores']['품행문제']} / 10", "해석": result["interpretations"]["품행문제"]},
        {"영역": "내면화문제", "하위척도": "정서증상", "문항": "3, 8, 13, 16, 24", "점수": f"{result['scale_scores']['정서증상']} / 10", "해석": result["interpretations"]["정서증상"]},
        {"영역": "내면화문제", "하위척도": "또래문제", "문항": "6, 11, 14, 19, 23", "점수": f"{result['scale_scores']['또래문제']} / 10", "해석": result["interpretations"]["또래문제"]},
        {"영역": "종합", "하위척도": "총난점", "문항": "외현화 + 내면화 (20문항)", "점수": f"{result['total_difficulty']} / 40", "해석": result["interpretations"]["총난점"]},
    ]
    st.table(pd.DataFrame(summary_rows))
