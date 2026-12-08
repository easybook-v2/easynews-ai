"""
RAG 시스템: 변환 예시를 벡터 데이터베이스에 저장하고 검색

LLM/임베딩은 OpenAI 호환 API라면 환경 변수만 바꿔서 교체할 수 있다. (OpenAI, Gemini 등)
  LLM_API_KEY      API 키 (없으면 OPENAI_API_KEY 사용)
  LLM_BASE_URL     OpenAI 호환 엔드포인트 (비우면 OpenAI)
  LLM_MODEL        채팅 모델 (기본값 gpt-4o-mini)
  EMBEDDING_MODEL  임베딩 모델 (기본값 text-embedding-ada-002)
"""

import json
import logging
import os
import time
from pathlib import Path
from typing import List, Dict
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from openai import RateLimitError
from langchain_core.documents import Document
from difficulty_levels import CONVERSION_EXAMPLES, get_example_for_rag

logger = logging.getLogger(__name__)

# 사전 계산한 FAISS 인덱스 위치 (build_index.py로 생성)
INDEX_DIR = Path(__file__).parent / "faiss_index"
LEVELS = range(1, 6)


def get_llm_settings() -> dict:
    """환경 변수에서 LLM/임베딩 설정을 읽는다."""
    return {
        "api_key": os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
        "base_url": os.getenv("LLM_BASE_URL") or None,
        "llm_model": os.getenv("LLM_MODEL") or "gpt-4o-mini",
        "embedding_model": os.getenv("EMBEDDING_MODEL") or "text-embedding-ada-002",
    }


def create_embeddings(settings: dict) -> OpenAIEmbeddings:
    kwargs = {"model": settings["embedding_model"], "api_key": settings["api_key"]}
    if settings["base_url"]:
        kwargs["base_url"] = settings["base_url"]
        # OpenAI 호환 서버(Gemini 등)는 토큰 ID 배열이 아닌 원문 문자열을 받는다.
        kwargs["check_embedding_ctx_length"] = False
    return OpenAIEmbeddings(**kwargs)


def _build_documents(level: int) -> List[Document]:
    """해당 레벨의 예시 데이터를 Document 목록으로 변환 (원본 텍스트 기준으로 검색)"""
    return [
        Document(
            page_content=example["original"],
            metadata={"converted": example["converted"], "level": level},
        )
        for example in get_example_for_rag(level)
    ]


def build_index(embeddings, directory: Path = INDEX_DIR, embedding_model: str = "",
                retry_wait: float = 30, max_retries: int = 6) -> None:
    """모든 레벨의 FAISS 인덱스를 만들어 디스크에 저장한다. (임베딩 API 호출 발생)

    무료 티어는 분당 요청 수 제한(예: Gemini 100건/분)이 있어서, 한도(429)에 걸리면
    잠시 기다렸다가 해당 레벨부터 다시 시도한다. meta.json은 마지막에 써서,
    중간에 실패한 반쪽짜리 인덱스가 사용되지 않게 한다.
    """
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / "meta.json"
    if meta_path.exists():
        meta_path.unlink()
    for level in LEVELS:
        documents = _build_documents(level)
        if not documents:
            continue
        for attempt in range(1, max_retries + 1):
            try:
                FAISS.from_documents(documents, embeddings).save_local(str(directory / f"level_{level}"))
                logger.info("레벨 %d 인덱스 저장 완료", level)
                break
            except RateLimitError:
                if attempt == max_retries:
                    raise
                logger.warning("요청 한도 초과: %.0f초 후 레벨 %d 재시도 (%d/%d)", retry_wait, level, attempt, max_retries)
                time.sleep(retry_wait)
    meta_path.write_text(json.dumps({"embedding_model": embedding_model}, ensure_ascii=False), encoding="utf-8")


class DifficultyConversionRAG:
    """난이도 변환을 위한 RAG 시스템"""

    def __init__(self, api_key: str = None):
        """
        RAG 시스템 초기화

        Args:
            api_key: LLM API 키 (없으면 환경 변수 사용)
        """
        settings = get_llm_settings()
        if api_key:
            settings["api_key"] = api_key
        self.settings = settings

        self.embeddings = create_embeddings(settings)
        llm_kwargs = {"model": settings["llm_model"], "api_key": settings["api_key"], "temperature": 0.3}  # 일관성을 위해 낮은 temperature 사용
        if settings["base_url"]:
            llm_kwargs["base_url"] = settings["base_url"]
        self.llm = ChatOpenAI(**llm_kwargs)
        self.vectorstores = {}  # 각 레벨별 vectorstore

        # 각 레벨별로 vectorstore 초기화
        self._initialize_vectorstores()

    def _load_saved_index(self) -> bool:
        """사전 계산된 인덱스가 있고 현재 임베딩 모델과 일치하면 불러온다."""
        meta_path = INDEX_DIR / "meta.json"
        if not meta_path.exists():
            return False
        saved_model = json.loads(meta_path.read_text(encoding="utf-8")).get("embedding_model")
        if saved_model != self.settings["embedding_model"]:
            logger.warning(
                "저장된 인덱스의 임베딩 모델(%s)이 현재 설정(%s)과 달라 인덱스를 새로 만듭니다. "
                "python build_index.py 로 다시 생성하세요.",
                saved_model, self.settings["embedding_model"],
            )
            return False
        try:
            for level in LEVELS:
                # 레포에 함께 커밋한 우리 자신의 인덱스 파일이므로 pickle 역직렬화를 허용한다.
                self.vectorstores[level] = FAISS.load_local(
                    str(INDEX_DIR / f"level_{level}"),
                    self.embeddings,
                    allow_dangerous_deserialization=True,
                )
            return True
        except Exception as e:
            logger.warning("저장된 인덱스를 불러오지 못해 새로 만듭니다: %s", e)
            self.vectorstores = {}
            return False

    def _initialize_vectorstores(self):
        """각 난이도 레벨별 벡터 스토어를 초기화 (저장된 인덱스 우선, 없으면 임베딩 API로 생성)"""
        if self._load_saved_index():
            logger.info("사전 계산된 FAISS 인덱스를 불러왔습니다.")
            return

        logger.info("FAISS 인덱스를 새로 생성합니다. (임베딩 API 호출 발생)")
        for level in LEVELS:
            documents = _build_documents(level)
            if documents:
                self.vectorstores[level] = FAISS.from_documents(documents, self.embeddings)

    def get_similar_examples(self, text: str, level: int, k: int = 2) -> List[Dict]:
        """
        입력 텍스트와 유사한 변환 예시를 검색

        Args:
            text: 검색할 텍스트
            level: 난이도 레벨
            k: 검색할 예시 개수

        Returns:
            유사한 변환 예시 리스트
        """
        if level not in self.vectorstores:
            return []

        # 유사한 문서 검색
        similar_docs = self.vectorstores[level].similarity_search(text, k=k)

        # 예시 데이터 추출
        examples = []
        for doc in similar_docs:
            examples.append({
                "original": doc.page_content,
                "converted": doc.metadata["converted"]
            })

        return examples

    def convert_text(self, text: str, level: int) -> str:
        """
        텍스트를 지정된 난이도로 변환

        Args:
            text: 변환할 원본 텍스트
            level: 목표 난이도 레벨 (1-5)

        Returns:
            변환된 텍스트
        """
        from difficulty_levels import get_conversion_prompt, DIFFICULTY_LEVELS

        # 레벨 5는 원문 그대로 반환
        if level == 5:
            return text

        # 유사한 예시 검색
        similar_examples = self.get_similar_examples(text, level, k=2)

        # 프롬프트 생성
        prompt = get_conversion_prompt(level, text)

        # 유사 예시를 프롬프트에 추가
        if similar_examples:
            prompt += "\n\n# 참고할 변환 예시:\n"
            for i, example in enumerate(similar_examples, 1):
                prompt += f"\n## 예시 {i}:\n"
                prompt += f"원문: {example['original']}\n"
                prompt += f"변환: {example['converted']}\n"

        # LLM을 사용하여 변환
        response = self.llm.invoke(prompt)

        # 응답에서 텍스트 추출
        converted_text = response.content.strip()

        return converted_text

    def batch_convert(self, texts: List[str], level: int) -> List[str]:
        """
        여러 텍스트를 한번에 변환

        Args:
            texts: 변환할 텍스트 리스트
            level: 목표 난이도 레벨

        Returns:
            변환된 텍스트 리스트
        """
        return [self.convert_text(text, level) for text in texts]


# 싱글톤 인스턴스
_rag_instance = None


def get_rag_system(api_key: str = None) -> DifficultyConversionRAG:
    """
    RAG 시스템의 싱글톤 인스턴스를 반환

    Args:
        api_key: LLM API 키

    Returns:
        RAG 시스템 인스턴스
    """
    global _rag_instance

    if _rag_instance is None:
        _rag_instance = DifficultyConversionRAG(api_key)

    return _rag_instance
