"""
FAISS 인덱스 사전 계산 스크립트

서버가 켜질 때마다 예시 130개를 임베딩 API로 다시 계산하면 느리고 무료 한도를 소모한다.
이 스크립트로 한 번만 계산해 faiss_index/ 에 저장하고, 그 폴더를 레포에 커밋한다.
임베딩 모델(EMBEDDING_MODEL)을 바꾸면 반드시 다시 실행해야 한다.

실행: python build_index.py
"""

from dotenv import load_dotenv

load_dotenv()

import logging  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

from rag_system import INDEX_DIR, build_index, create_embeddings, get_llm_settings  # noqa: E402


def main():
    settings = get_llm_settings()
    if not settings["api_key"]:
        raise SystemExit("LLM_API_KEY(또는 OPENAI_API_KEY)가 설정되지 않았습니다. .env 를 확인하세요.")

    print(f"임베딩 모델: {settings['embedding_model']}")
    build_index(create_embeddings(settings), INDEX_DIR, settings["embedding_model"])
    print(f"완료: {INDEX_DIR}")


if __name__ == "__main__":
    main()
