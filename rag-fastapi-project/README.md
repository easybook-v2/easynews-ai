# EasyBook AI - 읽기 난이도 조절 API

**"읽을 수 없던 책을, 누구나 이해할 수 있도록"**

텍스트의 읽기 난이도를 1-5단계로 자동 조절하는 AI 기반 API입니다.

## 핵심 기능

- 📚 **5단계 난이도 조절**: 동화책 수준부터 원문 수준까지
- 🎯 **의미 보존**: 원문의 핵심 의미를 유지하면서 난이도만 조절
- 🤖 **AI 기반 변환**: GPT-4o-mini + RAG 기술 활용
- 📊 **분량 유지**: 원문과 비슷한 분량 유지

## 난이도 레벨

| 레벨 | 대상 독자 | 특징 |
|------|-----------|------|
| 1 | 초등 저학년 (동화책 수준) | 쉬운 일상 단어, 한자어→순우리말, 짧은 문장 |
| 2 | 초등 고학년 | 기본 일상 어휘, 쉬운 한자어 유지 |
| 3 | 중학생 | 일반 교육 어휘, 중학교 수준 한자어 |
| 4 | 고등학생/일반 성인 | 다양한 어휘, 전문 용어 사용 가능 |
| 5 | 원문 수준 | 원문 그대로 유지 |

## 설치 및 실행

### 1. 환경 설정

```bash
cd rag-fastapi-project

# 가상환경 활성화 (이미 설치되어 있음)
source .venv/bin/activate  # Mac/Linux
# 또는
.venv\Scripts\activate  # Windows
```

### 2. LLM API 키 설정

`.env.example`을 `.env`로 복사한 뒤 키를 입력하세요. OpenAI 호환 API라면 환경 변수만 바꿔서 쓸 수 있습니다.

```bash
# Google Gemini 무료 키 예시 (https://aistudio.google.com 에서 발급)
LLM_API_KEY="..."
LLM_BASE_URL="https://generativelanguage.googleapis.com/v1beta/openai/"
LLM_MODEL="gemini-flash-lite-latest"
EMBEDDING_MODEL="gemini-embedding-001"

# OpenAI를 쓰려면 아래 한 줄만 설정 (기본 모델: gpt-4o-mini)
# OPENAI_API_KEY="sk-..."
```

### 2-1. FAISS 인덱스 사전 계산 (권장)

서버가 켜질 때마다 예시 130개를 임베딩하면 느리고 API 한도를 소모합니다. 한 번만 계산해서 저장해 두세요.

```bash
python build_index.py   # faiss_index/ 생성 -> 레포에 커밋
```

`EMBEDDING_MODEL`을 바꾸면 다시 실행해야 합니다. (모델이 다르면 서버가 경고 후 인덱스를 새로 만듭니다.)

### 3. 서버 실행

```bash
uvicorn main:app --reload
```

서버가 `http://localhost:8000`에서 실행됩니다.

### 4. API 문서 확인

브라우저에서 다음 주소를 열어 인터랙티브 API 문서를 확인하세요:

- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API 엔드포인트

### 1. 루트 엔드포인트

```bash
GET /
```

API 상태 및 사용 가능한 엔드포인트 확인

**응답 예시:**
```json
{
  "message": "EasyBook AI - 읽기 난이도 조절 API에 오신 것을 환영합니다!",
  "version": "1.0.0",
  "endpoints": {
    "POST /convert": "텍스트 난이도 변환",
    "GET /levels": "난이도 레벨 정보 조회"
  }
}
```

### 2. 난이도 레벨 정보 조회

```bash
GET /levels
GET /levels/{level}
```

모든 난이도 레벨 또는 특정 레벨의 정보를 조회합니다.

**요청 예시:**
```bash
curl http://localhost:8000/levels/2
```

**응답 예시:**
```json
{
  "level": 2,
  "name": "초등 고학년 수준",
  "description": "초등 5-6학년 독자를 위한 수준",
  "features": [
    "기본적인 일상 어휘 사용",
    "쉬운 한자어는 유지, 어려운 한자어는 쉬운 말로 대체",
    "문장 길이를 적당하게 (20-30자 내외)"
  ]
}
```

### 3. 텍스트 난이도 변환 (핵심 기능)

```bash
POST /convert
```

텍스트의 읽기 난이도를 지정된 레벨로 변환합니다.

**요청 예시:**
```bash
curl -X POST "http://localhost:8000/convert" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "경제학에서 수요와 공급의 법칙은 시장 가격 결정의 근본적인 메커니즘이다.",
    "target_level": 2
  }'
```

**응답 예시:**
```json
{
  "original_text": "경제학에서 수요와 공급의 법칙은 시장 가격 결정의 근본적인 메커니즘이다.",
  "converted_text": "경제에서 물건 값은 어떻게 정해질까요? 사람들이 사고 싶어 하는 양과 팔고 싶어 하는 양이 만나는 곳에서 값이 정해집니다.",
  "target_level": 2,
  "level_name": "초등 고학년 수준"
}
```

### 4. 책 본문에서 어휘 테스트 단어 추출

```bash
POST /extract-words
```

책 본문에서 독자의 어휘 수준을 가늠할 단어를 뽑고 난이도 레벨(1-5)을 매깁니다.
LLM이 후보를 제안하면, 서버가 **본문에 실제로 나오는 단어인지**, 한글 2~8자 사전형인지, 레벨이 1-5인지,
중복은 없는지 검증해서 통과한 것만 돌려줍니다. 본문에 해당 레벨 단어가 없으면 그 레벨은 비어 있을 수 있습니다.

```bash
curl -X POST "http://localhost:8000/extract-words" \
  -H "Content-Type: application/json" \
  -d '{"text": "그는 낮은 목소리로 시를 읊조렸다. 권세와 부귀를 한탄했다.", "count": 25}'
```

```json
{"words": [{"word": "읊조리다", "level": 3}, {"word": "권세", "level": 3}]}
```

- `text`: 책 본문 (최대 50,000자, 프롬프트에는 앞 10,000자만 사용)
- `count`: 뽑을 최대 개수 (기본 25, 최대 50)
- easybook-api 의 `POST /books/{bookId}/words/extract` 가 이 엔드포인트를 호출해 결과를 DB에 저장합니다.

## Python에서 사용하기

### 기본 사용법

```python
import requests

# API 엔드포인트
url = "http://localhost:8000/convert"

# 변환할 텍스트
data = {
    "text": "인공지능은 인간의 학습능력과 추론능력을 구현한 시스템이다.",
    "target_level": 1  # 동화책 수준으로 변환
}

# API 호출
response = requests.post(url, json=data)
result = response.json()

print(f"원문: {result['original_text']}")
print(f"변환: {result['converted_text']}")
```

### 테스트 스크립트 실행

프로젝트에 포함된 테스트 스크립트를 실행하여 API를 테스트할 수 있습니다:

```bash
python test_api.py
```

## 프로젝트 구조

```
rag-fastapi-project/
├── main.py                 # FastAPI 애플리케이션 메인 파일
├── difficulty_levels.py    # 난이도 레벨 정의 및 프롬프트
├── rag_system.py          # RAG 시스템 (벡터 DB + LLM)
├── word_extraction.py     # 책 본문에서 어휘 테스트 단어 추출 (LLM 후보 + 코드 검증)
├── test_word_extraction.py # 단어 추출 단위 테스트 (python -m unittest)
├── test_api.py            # API 테스트 스크립트
├── requirements.txt       # 패키지 의존성
├── .env                   # 환경 변수 (API 키)
└── README.md             # 사용 가이드
```

## 기술 스택

- **FastAPI**: 고성능 웹 프레임워크
- **LangChain**: LLM 애플리케이션 프레임워크
- **OpenAI GPT-4o-mini**: 텍스트 변환 모델
- **FAISS**: 벡터 데이터베이스 (유사 예시 검색)
- **Sentence Transformers**: 임베딩 생성

## RAG 시스템

이 API는 RAG (Retrieval-Augmented Generation) 기술을 활용합니다:

1. **변환 예시 저장**: 각 난이도별 변환 예시를 벡터 데이터베이스에 저장
2. **유사 예시 검색**: 입력 텍스트와 유사한 변환 예시를 검색
3. **컨텍스트 제공**: 검색된 예시를 프롬프트에 포함하여 LLM에 전달
4. **일관성 향상**: 유사한 스타일로 변환하여 품질 향상

## 변환 원칙

✅ **유지해야 할 것:**
- 원문의 핵심 의미와 내용
- 전체적인 문장 분량
- 정보의 정확성

✅ **조절할 수 있는 것:**
- 어휘 선택 (한자어 ↔ 순우리말)
- 문장 길이와 구조
- 표현의 난이도

❌ **하지 말아야 할 것:**
- 의미 변경 또는 왜곡
- 정보 추가 또는 삭제
- 지나친 분량 변경

## 사용 예시

### 예시 1: 경제 텍스트

**원문 (레벨 5):**
> 경제학에서 수요와 공급의 법칙은 시장 가격 결정의 근본적인 메커니즘이다. 재화의 가격은 수요와 공급이 균형을 이루는 지점에서 형성된다.

**레벨 1 (동화책):**
> 물건 값은 사고 싶어 하는 사람과 팔고 싶어 하는 사람이 만나서 정해져요. 사고 싶어 하는 사람이 많으면 값이 올라가고, 팔고 싶어 하는 사람이 많으면 값이 내려가요.

**레벨 2 (초등 고학년):**
> 경제에서 물건 값은 어떻게 정해질까요? 사람들이 사고 싶어 하는 양과 팔고 싶어 하는 양이 만나는 곳에서 값이 정해집니다. 이것을 수요와 공급의 법칙이라고 해요.

**레벨 3 (중학생):**
> 경제학에서 수요와 공급의 법칙은 시장 가격이 어떻게 정해지는지 설명하는 기본 원리입니다. 물건의 가격은 사람들이 사려는 양(수요)과 파는 사람이 내놓는 양(공급)이 같아지는 곳에서 결정됩니다.

## 라이선스

이 프로젝트는 교육 및 연구 목적으로 개발되었습니다.

## 문의 및 기여

문제 발생시 이슈를 등록하거나 기여를 환영합니다!

---

**EasyBook AI** - 독서 접근성 향상 & 지식 격차 해소 🚀
