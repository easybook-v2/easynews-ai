import os
import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import RateLimitError
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from rag_system import get_rag_system, get_llm_settings
from difficulty_levels import DIFFICULTY_LEVELS
from word_extraction import extract_words

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 환경 변수 로드
load_dotenv()

app = FastAPI(
    title="EasyBook AI - 읽기 난이도 조절 API",
    description="텍스트의 읽기 난이도를 1-5단계로 조절하는 AI 기반 API입니다.",
    version="1.0.0",
)

# CORS 설정: ALLOWED_ORIGINS(쉼표 구분)로 제한, 미설정 시 모두 허용
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],  # 모든 HTTP 메서드 허용
    allow_headers=["*"],  # 모든 헤더 허용
)

# RAG 시스템 (싱글톤, 첫 요청 시 지연 초기화)
# 서버리스(Vercel)에서는 startup 이벤트가 보장되지 않으므로 첫 요청에서 초기화한다.
rag_system = None


def get_rag():
    """RAG 시스템을 (필요하면) 초기화해서 반환. API 키가 없으면 None."""
    global rag_system
    if rag_system is None:
        api_key = get_llm_settings()["api_key"]
        if not api_key or api_key in ("your_api_key_here", "sk-your-api-key"):
            logger.warning("LLM_API_KEY(또는 OPENAI_API_KEY)가 설정되지 않았습니다. 환경 변수를 확인하세요.")
            return None
        rag_system = get_rag_system(api_key)
        logger.info("RAG 시스템이 초기화되었습니다.")
    return rag_system


class ConversionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000, description="변환할 원본 텍스트 (한 페이지 분량)")
    target_level: int = Field(..., ge=1, le=5, description="목표 난이도 레벨 (1: 동화책 수준, 5: 원문 수준)")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "경제학에서 수요와 공급의 법칙은 시장 가격 결정의 근본적인 메커니즘이다. 재화의 가격은 수요와 공급이 균형을 이루는 지점에서 형성된다.",
                "target_level": 2
            }
        }


class ConversionResponse(BaseModel):
    original_text: str = Field(..., description="원본 텍스트")
    converted_text: str = Field(..., description="변환된 텍스트")
    target_level: int = Field(..., description="목표 난이도 레벨")
    level_name: str = Field(..., description="난이도 레벨 이름")

    class Config:
        json_schema_extra = {
            "example": {
                "original_text": "경제학에서 수요와 공급의 법칙은 시장 가격 결정의 근본적인 메커니즘이다.",
                "converted_text": "경제에서 물건 값은 어떻게 정해질까요? 사람들이 사고 싶어 하는 양과 팔고 싶어 하는 양이 만나는 곳에서 값이 정해집니다.",
                "target_level": 2,
                "level_name": "초등 고학년 수준"
            }
        }


class LevelInfo(BaseModel):
    level: int
    name: str
    description: str
    features: list[str]


class WordKnowledge(BaseModel):
    word: str = Field(..., description="단어")
    knows: bool = Field(..., description="단어를 아는지 여부 (True: 안다, False: 모른다)")


class WordEvaluationRequest(BaseModel):
    words: list[WordKnowledge] = Field(..., min_length=9, max_length=9, description="평가할 단어 9개와 아는지 여부")

    class Config:
        json_schema_extra = {
            "example": {
                "words": [
                    {"word": "사과", "knows": True},
                    {"word": "경제학", "knows": True},
                    {"word": "형이상학", "knows": False},
                    {"word": "놀이터", "knows": True},
                    {"word": "민주주의", "knows": True},
                    {"word": "DNA", "knows": True},
                    {"word": "맛있다", "knows": True},
                    {"word": "권력의지", "knows": False},
                    {"word": "컴퓨터", "knows": True}
                ]
            }
        }


class WordAnalysis(BaseModel):
    word: str = Field(..., description="단어")
    knows: bool = Field(..., description="아는지 여부")
    word_level: int = Field(..., description="이 단어의 난이도 레벨 (1-5)")
    word_level_name: str = Field(..., description="이 단어의 난이도 레벨 이름")


class WordEvaluationResponse(BaseModel):
    words: list[WordAnalysis] = Field(..., description="분석된 단어 목록")
    estimated_level: int = Field(..., description="추정되는 사용자의 읽기 수준 (1-5)")
    estimated_level_name: str = Field(..., description="추정되는 사용자의 읽기 수준 이름")
    explanation: str = Field(..., description="레벨 판정 근거")

    class Config:
        json_schema_extra = {
            "example": {
                "words": [
                    {"word": "사과", "knows": True, "word_level": 1, "word_level_name": "동화책 수준"},
                    {"word": "경제학", "knows": True, "word_level": 3, "word_level_name": "중학생 수준"}
                ],
                "estimated_level": 3,
                "estimated_level_name": "중학생 수준",
                "explanation": "레벨 1-3의 단어를 모두 알고 있어 중학생 수준으로 판정됩니다."
            }
        }


@app.get("/")
def read_root():
    """API 상태 확인"""
    return {
        "message": "EasyBook AI - 읽기 난이도 조절 API에 오신 것을 환영합니다!",
        "version": "1.0.0",
        "endpoints": {
            "POST /convert": "텍스트 난이도 변환",
            "POST /evaluate-words": "단어 난이도 평가",
            "POST /extract-words": "책 본문에서 어휘 테스트용 단어 추출",
            "GET /levels": "난이도 레벨 정보 조회",
            "GET /levels/{level}": "특정 난이도 레벨 정보 조회"
        }
    }


@app.get("/levels", response_model=list[LevelInfo])
def get_all_levels():
    """모든 난이도 레벨 정보 조회"""
    levels = []
    for level, info in DIFFICULTY_LEVELS.items():
        levels.append(
            LevelInfo(
                level=level,
                name=info["name"],
                description=info["description"],
                features=info["features"]
            )
        )
    return levels


@app.get("/levels/{level}", response_model=LevelInfo)
def get_level_info(level: int):
    """특정 난이도 레벨 정보 조회"""
    if level not in DIFFICULTY_LEVELS:
        raise HTTPException(
            status_code=404,
            detail=f"레벨 {level}을 찾을 수 없습니다. 1-5 사이의 값을 입력하세요."
        )

    info = DIFFICULTY_LEVELS[level]
    return LevelInfo(
        level=level,
        name=info["name"],
        description=info["description"],
        features=info["features"]
    )


@app.post("/convert", response_model=ConversionResponse)
async def convert_difficulty(request: ConversionRequest):
    """
    텍스트의 읽기 난이도를 변환합니다.

    - **text**: 변환할 원본 텍스트 (한 페이지 분량 권장)
    - **target_level**: 목표 난이도 레벨 (1-5)
      - 1: 동화책 수준 (초등 저학년)
      - 2: 초등 고학년 수준
      - 3: 중학생 수준
      - 4: 고등학생/일반 성인 수준
      - 5: 원문 수준
    """
    rag_system = get_rag()

    # 간단한 로그
    logger.info(f"[변환 요청] 레벨 {request.target_level} | 원문: {request.text[:50]}...")

    if rag_system is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 시스템이 초기화되지 않았습니다. LLM_API_KEY를 확인하세요."
        )

    if request.target_level not in DIFFICULTY_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"유효하지 않은 난이도 레벨입니다. 1-5 사이의 값을 입력하세요."
        )

    try:
        # 난이도 변환 수행
        converted_text = rag_system.convert_text(request.text, request.target_level)
        logger.info(f"[변환 완료] {converted_text}")

        return ConversionResponse(
            original_text=request.text,
            converted_text=converted_text,
            target_level=request.target_level,
            level_name=DIFFICULTY_LEVELS[request.target_level]["name"]
        )

    except RateLimitError as e:
        # 무료 한도(분당/일일) 초과. 호출한 쪽이 일반 오류와 구분해 원문으로 대체할 수 있게 429로 알린다.
        logger.warning("[변환 한도 초과] %s", e)
        raise HTTPException(
            status_code=429,
            detail="AI 변환 한도를 초과했습니다. 잠시 후 다시 시도하세요."
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"텍스트 변환 중 오류가 발생했습니다: {str(e)}"
        )


@app.post("/evaluate-words", response_model=WordEvaluationResponse)
async def evaluate_words(request: WordEvaluationRequest):
    """
    사용자가 아는 단어를 기반으로 읽기 수준을 평가합니다.

    - **words**: 9개 단어와 각 단어를 아는지 여부

    사용자가 아는 단어를 분석하여 1-5 레벨로 읽기 수준을 추정합니다:
      - 1: 동화책 수준 (초등 저학년)
      - 2: 초등 고학년 수준
      - 3: 중학생 수준
      - 4: 고등학생/일반 성인 수준
      - 5: 전문가/학술 수준
    """
    rag_system = get_rag()

    if rag_system is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 시스템이 초기화되지 않았습니다. LLM_API_KEY를 확인하세요."
        )

    if len(request.words) != 9:
        raise HTTPException(
            status_code=400,
            detail=f"정확히 9개의 단어가 필요합니다. 현재 {len(request.words)}개의 단어가 제공되었습니다."
        )

    try:
        # 1단계: 각 단어의 난이도 평가
        words_str = ', '.join([w.word for w in request.words])

        prompt = f"""당신은 한국어 단어의 난이도를 평가하는 전문가입니다.
다음 9개 단어의 읽기 난이도를 1-5 레벨로 평가하세요.

# 난이도 레벨 기준:
1. **레벨 1 (동화책 수준)**: 초등 저학년(7-9세)이 이해할 수 있는 일상 단어
   - 예: 사과, 집, 엄마, 친구, 예쁘다, 먹다

2. **레벨 2 (초등 고학년 수준)**: 초등 고학년(10-12세)이 이해할 수 있는 단어
   - 예: 컴퓨터, 환경, 건강, 과학, 발명

3. **레벨 3 (중학생 수준)**: 중학생(13-15세)이 배우는 한자어나 학술 용어
   - 예: 경제학, 민주주의, 광합성, 문화, 역사

4. **레벨 4 (고등학생/일반 성인 수준)**: 고등학생이나 일반 성인이 이해하는 복잡한 개념
   - 예: 자본주의, 생태계, 헌법, 철학, DNA

5. **레벨 5 (전문가/학술 수준)**: 전문 지식이 필요한 고급 학술 용어나 철학 개념
   - 예: 형이상학, 실존주의, 권력의지, 변증법, 양자역학

# 평가할 단어:
{words_str}

# 출력 형식:
각 단어에 대해 다음 형식으로 정확히 답변하세요:

단어: [단어]
레벨: [1-5 중 하나]

---

모든 9개 단어에 대해 위 형식으로 답변하세요."""

        # LLM 호출로 각 단어의 난이도 평가
        response = rag_system.llm.invoke(prompt)
        result_text = response.content.strip()

        # 결과 파싱
        word_levels = {}
        current_word = None
        current_level = None

        lines = result_text.split('\n')
        for line in lines:
            line = line.strip()
            if not line or line == '---':
                if current_word and current_level:
                    word_levels[current_word] = current_level
                    current_word = None
                    current_level = None
                continue

            if line.startswith('단어:'):
                current_word = line.replace('단어:', '').strip()
            elif line.startswith('레벨:'):
                try:
                    current_level = int(line.replace('레벨:', '').strip())
                except ValueError:
                    current_level = None

        # 마지막 단어 처리
        if current_word and current_level:
            word_levels[current_word] = current_level

        # 2단계: 단어 분석 결과 생성 및 사용자 레벨 추정
        word_analyses = []
        known_words_by_level = {1: [], 2: [], 3: [], 4: [], 5: []}

        for word_knowledge in request.words:
            word = word_knowledge.word
            knows = word_knowledge.knows
            word_level = word_levels.get(word, 3)  # 기본값 3

            word_analyses.append(WordAnalysis(
                word=word,
                knows=knows,
                word_level=word_level,
                word_level_name=DIFFICULTY_LEVELS[word_level]["name"]
            ))

            if knows:
                known_words_by_level[word_level].append(word)

        # 3단계: 사용자 레벨 추정
        # 알고 있는 단어 중 가장 높은 레벨 찾기
        estimated_level = 1
        for level in range(5, 0, -1):
            if known_words_by_level[level]:
                estimated_level = level
                break

        # 더 정교한 추정: 하위 레벨을 모두 알아야 상위 레벨 인정
        # 레벨 1-2 단어 중 아는 것이 있는지 확인
        knows_basic = any(known_words_by_level[1]) or any(known_words_by_level[2])
        knows_intermediate = any(known_words_by_level[3])
        knows_advanced = any(known_words_by_level[4])
        knows_expert = any(known_words_by_level[5])

        # 레벨 결정 로직
        if knows_expert and knows_advanced:
            estimated_level = 5
            explanation = f"전문가 수준의 단어({', '.join(known_words_by_level[5])})를 알고 있어 레벨 5로 판정됩니다."
        elif knows_advanced and knows_intermediate:
            estimated_level = 4
            explanation = f"고급 단어({', '.join(known_words_by_level[4])})를 알고 있어 레벨 4로 판정됩니다."
        elif knows_intermediate and knows_basic:
            estimated_level = 3
            explanation = f"중급 단어({', '.join(known_words_by_level[3])})를 알고 있어 레벨 3으로 판정됩니다."
        elif knows_basic:
            total_basic = len(known_words_by_level[1]) + len(known_words_by_level[2])
            if total_basic >= 2:
                estimated_level = 2
                explanation = f"기초 단어 {total_basic}개를 알고 있어 레벨 2로 판정됩니다."
            else:
                estimated_level = 1
                explanation = f"기초 단어를 일부 알고 있어 레벨 1로 판정됩니다."
        else:
            estimated_level = 1
            explanation = "아는 단어가 제한적이어서 레벨 1로 판정됩니다."

        return WordEvaluationResponse(
            words=word_analyses,
            estimated_level=estimated_level,
            estimated_level_name=DIFFICULTY_LEVELS[estimated_level]["name"],
            explanation=explanation
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"단어 평가 중 오류가 발생했습니다: {str(e)}"
        )


class ExtractWordsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=50000, description="단어를 뽑을 책 본문")
    count: int = Field(25, ge=1, le=50, description="뽑을 단어 최대 개수")


class ExtractedWord(BaseModel):
    word: str = Field(..., description="단어 (사전형)")
    level: int = Field(..., ge=1, le=5, description="난이도 레벨 (1-5)")


class ExtractWordsResponse(BaseModel):
    words: list[ExtractedWord]


@app.post("/extract-words", response_model=ExtractWordsResponse)
async def extract_book_words(request: ExtractWordsRequest):
    """
    책 본문에서 어휘 테스트용 단어를 뽑고 난이도 레벨(1-5)을 매깁니다.

    LLM이 후보를 제안하고, 본문에 실제로 나오는 단어인지 등은 서버가 검증합니다.
    결과가 없으면 words 는 빈 목록입니다.
    """
    rag_system = get_rag()

    if rag_system is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 시스템이 초기화되지 않았습니다. LLM_API_KEY를 확인하세요."
        )

    try:
        words = extract_words(rag_system.llm, request.text, request.count)
    except Exception as e:
        logger.exception("단어 추출 실패")
        raise HTTPException(
            status_code=500,
            detail=f"단어 추출 중 오류가 발생했습니다: {str(e)}"
        )

    logger.info(f"[단어 추출] 요청 {request.count}개 -> 검증 통과 {len(words)}개")
    return ExtractWordsResponse(words=words)


# To run this application:
# 1. Make sure you have an OpenAI API key in your .env file
#    (e.g., LLM_API_KEY="...")
# 2. Run the server with: uvicorn main:app --reload
# 3. Visit http://localhost:8000/docs for interactive API documentation
