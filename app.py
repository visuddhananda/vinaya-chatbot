import streamlit as st
import requests
import os
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- 설정 (배포용 보안 설정) ---
# 로컬 테스트 시에는 streamlit secrets 설정 파일(.streamlit/secrets.toml)을 사용하거나
# 직접 입력하는 창을 만들 수 있습니다. 배포 시에는 Streamlit Cloud 관리자 화면에서 입력합니다.
if "GROQ_API_KEY" in st.secrets:
    GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
else:
    st.sidebar.warning("Groq API 키가 설정되지 않았습니다. Secrets에 입력해주세요.")
    GROQ_API_KEY = st.sidebar.text_input("Groq API Key", type="password")
GITHUB_RAW_URL = "https://raw.githubusercontent.com/visuddhananda/vinaya/main/README.org"
LOCAL_FILE_PATH = "vinaya/README.org"

st.set_page_config(page_title="Vinaya 율장 챗봇", page_icon="🙏")
st.title("🙏 Vinaya 지식 베이스 챗봇 (지능형 섹션 모드)")

# --- 데이터 로드 및 섹션 나누기 ---
@st.cache_data
def load_and_split_sections():
    text = ""
    try:
        response = requests.get(GITHUB_RAW_URL, timeout=10)
        response.raise_for_status()
        text = response.text
    except:
        if os.path.exists(LOCAL_FILE_PATH):
            with open(LOCAL_FILE_PATH, "r", encoding="utf-8") as f:
                text = f.read()
    
    if not text:
        return None

    # Org-mode 헤더 (*, **, ***)를 기준으로 섹션 나누기
    sections = re.split(r'\n(?=\*+ )', text)
    return sections

sections = load_and_split_sections()

# --- 관련 섹션 찾기 함수 ---
def find_relevant_sections(query, sections, top_n=3):
    # 간단한 키워드 매칭 점수 계산
    scored_sections = []
    query_words = query.split()
    
    for section in sections:
        score = 0
        for word in query_words:
            if word in section:
                score += section.count(word)
        if score > 0:
            scored_sections.append((score, section))
    
    # 점수순 정렬
    scored_sections.sort(key=lambda x: x[0], reverse=True)
    
    # 상위 N개 섹션 합치기 (토큰 제한을 고려하여 적절히 조절)
    combined_context = "\n\n---\n\n".join([s[1] for s in scored_sections[:top_n]])
    return combined_context if combined_context else "관련 내용을 찾을 수 없습니다."

# --- 메인 챗봇 로직 ---
if sections:
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.3-70b-versatile",
        temperature=0
    )

    template = """당신은 불교 율장(Vinaya) 전문가입니다. 
아래 제공된 [관련 섹션]의 내용을 바탕으로 사용자의 질문에 답변하세요. 

[지침]:
1. 반드시 제공된 [관련 섹션] 내용만을 바탕으로 답변하세요.
2. 질문과 가장 관련 있는 정보를 찾아 상세히 설명하세요.
3. 문서에 절대 내용이 없다면 "문서 내에서 관련 내용을 찾을 수 없습니다."라고 답하세요.
4. 답변은 한국어로 정중하게 하세요.

[관련 섹션]:
{context}

질문: {question}
답변:"""

    prompt_template = ChatPromptTemplate.from_template(template)
    chain = prompt_template | llm | StrOutputParser()

    # 채팅 UI
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_input := st.chat_input("질문을 입력하세요..."):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("관련 내용을 분석 중입니다..."):
                try:
                    # 질문과 관련된 섹션만 추출하여 토큰 제한(12,000)을 지킴
                    context = find_relevant_sections(user_input, sections)
                    
                    if context == "관련 내용을 찾을 수 없습니다.":
                        full_response = "죄송합니다. 제공된 문서 내에서 해당 질문과 관련된 내용을 찾을 수 없습니다."
                    else:
                        full_response = chain.invoke({"context": context, "question": user_input})
                    
                    st.markdown(full_response)
                except Exception as e:
                    if "rate_limit_exceeded" in str(e):
                        st.error("요청이 너무 큽니다. 질문을 더 짧게 입력해 주세요.")
                    else:
                        st.error(f"오류 발생: {e}")
                    full_response = "답변 생성 중 오류가 발생했습니다."
        
        st.session_state.messages.append({"role": "assistant", "content": full_response})
else:
    st.warning("데이터 로드에 실패했습니다.")
