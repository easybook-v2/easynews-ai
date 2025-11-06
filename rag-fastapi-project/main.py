import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from dotenv import load_dotenv

from rag_system import get_rag_system
from difficulty_levels import DIFFICULTY_LEVELS

# 환경 변수 로드
load_dotenv()

app = FastAPI(
    title="EasyBook AI - 읽기 난이도 조절 API",
    description="텍스트의 읽기 난이도를 1-5단계로 조절하는 AI 기반 API입니다.",
    version="1.0.0",
)

# CORS 설정 추가
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 모든 origin 허용 (개발용)
    allow_credentials=True,
    allow_methods=["*"],  # 모든 HTTP 메서드 허용
    allow_headers=["*"],  # 모든 헤더 허용
)

# RAG 시스템 초기화 (싱글톤)
rag_system = None


@app.on_event("startup")
async def startup_event():
    """서버 시작시 RAG 시스템 초기화"""
    global rag_system
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if not openai_api_key or openai_api_key == "your_api_key_here":
        print("Warning: OPENAI_API_KEY가 설정되지 않았습니다. .env 파일을 확인하세요.")
    else:
        rag_system = get_rag_system(openai_api_key)
        print("RAG 시스템이 초기화되었습니다.")


class ConversionRequest(BaseModel):
    text: str = Field(..., description="변환할 원본 텍스트 (한 페이지 분량)")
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


@app.get("/")
def read_root():
    """API 상태 확인"""
    return {
        "message": "EasyBook AI - 읽기 난이도 조절 API에 오신 것을 환영합니다!",
        "version": "1.0.0",
        "endpoints": {
            "POST /convert": "텍스트 난이도 변환",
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
    global rag_system

    if rag_system is None:
        raise HTTPException(
            status_code=503,
            detail="RAG 시스템이 초기화되지 않았습니다. OPENAI_API_KEY를 확인하세요."
        )

    if request.target_level not in DIFFICULTY_LEVELS:
        raise HTTPException(
            status_code=400,
            detail=f"유효하지 않은 난이도 레벨입니다. 1-5 사이의 값을 입력하세요."
        )

    try:
        # 난이도 변환 수행
        converted_text = rag_system.convert_text(request.text, request.target_level)

        return ConversionResponse(
            original_text=request.text,
            converted_text=converted_text,
            target_level=request.target_level,
            level_name=DIFFICULTY_LEVELS[request.target_level]["name"]
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"텍스트 변환 중 오류가 발생했습니다: {str(e)}"
        )


# To run this application:
# 1. Make sure you have an OpenAI API key in your .env file
#    (e.g., OPENAI_API_KEY="sk-...")
# 2. Run the server with: uvicorn main:app --reload
# 3. Visit http://localhost:8000/docs for interactive API documentation
