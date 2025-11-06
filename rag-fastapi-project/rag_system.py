"""
RAG 시스템: 변환 예시를 벡터 데이터베이스에 저장하고 검색
"""

import os
from typing import List, Dict
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.documents import Document
from difficulty_levels import CONVERSION_EXAMPLES, get_example_for_rag


class DifficultyConversionRAG:
    """난이도 변환을 위한 RAG 시스템"""

    def __init__(self, openai_api_key: str = None):
        """
        RAG 시스템 초기화

        Args:
            openai_api_key: OpenAI API 키
        """
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key

        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(
            model_name="gpt-4o-mini",
            temperature=0.3  # 일관성을 위해 낮은 temperature 사용
        )
        self.vectorstores = {}  # 각 레벨별 vectorstore

        # 각 레벨별로 vectorstore 초기화
        self._initialize_vectorstores()

    def _initialize_vectorstores(self):
        """각 난이도 레벨별로 벡터 스토어를 초기화"""
        for level in range(1, 6):
            # 해당 레벨의 예시 데이터 가져오기
            examples = get_example_for_rag(level)

            # Document 객체로 변환
            documents = []
            for example in examples:
                # 원본 텍스트를 기준으로 저장
                doc = Document(
                    page_content=example["original"],
                    metadata={
                        "converted": example["converted"],
                        "level": level
                    }
                )
                documents.append(doc)

            # FAISS 벡터 스토어 생성
            if documents:
                self.vectorstores[level] = FAISS.from_documents(
                    documents,
                    self.embeddings
                )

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


def get_rag_system(openai_api_key: str = None) -> DifficultyConversionRAG:
    """
    RAG 시스템의 싱글톤 인스턴스를 반환

    Args:
        openai_api_key: OpenAI API 키

    Returns:
        RAG 시스템 인스턴스
    """
    global _rag_instance

    if _rag_instance is None:
        _rag_instance = DifficultyConversionRAG(openai_api_key)

    return _rag_instance
