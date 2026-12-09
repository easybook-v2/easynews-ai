"""책 본문에서 어휘 테스트용 단어를 뽑는다.

LLM은 후보 단어와 난이도 레벨만 제안하고, 본문에 실제로 나오는 단어인지 등은
코드가 검증한다. (LLM이 없는 단어를 지어내거나 본문과 무관한 단어를 채우는 것을 막기 위함)
"""
import json
import logging
import re
import time
from typing import Dict, List

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3  # LLM 출력이 비거나 일시 오류일 때 시도할 최대 횟수
ERROR_RETRY_DELAY_SEC = 2  # 호출 오류(분당 한도 429 등) 뒤 재시도 전에 기다리는 시간
MAX_TEXT_CHARS = 10000 # 프롬프트에 넣을 본문 최대 길이 (비용/한도 보호)
LEVELS = range(1, 6)
_WORD_PATTERN = re.compile(r"^[가-힣]{2,8}$")

_LEVEL_GUIDE = """\
- 레벨 1 (동화책 수준): 초등 저학년이 아는 일상 단어. 예: 사과, 친구, 예쁘다
- 레벨 2 (초등 고학년 수준): 초등 고학년이 아는 단어. 예: 환경, 건강, 발명
- 레벨 3 (중학생 수준): 중학생이 배우는 한자어나 학술 용어. 예: 경제학, 광합성, 역사
- 레벨 4 (고등학생/일반 성인 수준): 복잡한 개념어. 예: 자본주의, 생태계, 헌법
- 레벨 5 (전문가/학술 수준): 전문 지식이 필요한 고급 어휘. 예: 형이상학, 변증법"""


def build_extraction_prompt(text: str, count: int) -> str:
    """단어 추출용 프롬프트를 만든다. 본문이 너무 길면 앞부분만 사용한다."""
    excerpt = text[:MAX_TEXT_CHARS]
    return f"""당신은 한국어 어휘 난이도 전문가입니다.
아래 본문에서 독자의 어휘 수준을 가늠할 단어를 최대 {count}개 뽑고, 각 단어의 난이도 레벨(1~5)을 매기세요.

# 레벨 기준
{_LEVEL_GUIDE}

# 규칙
- 명사, 동사, 형용사만 뽑습니다. 조사, 어미, 접속어는 제외합니다.
- 인명, 지명 등 고유명사는 제외합니다.
- 너무 희귀한 고어나 방언은 난이도 지표가 되지 않으므로 제외합니다.
- 레벨 1~5가 고르게 섞이도록 하되, 본문에 해당 레벨 단어가 없으면 있는 만큼만 뽑습니다.
- "word"는 사전형(기본형)으로, 한글 2~8자로만 씁니다. (예: 읊조렸다 -> 읊조리다)
- "surface"는 본문에 나온 그대로의 형태입니다. 본문에서 그대로 복사하세요. (예: 읊조렸다)

# 출력 형식
다른 설명 없이 JSON 배열만 출력합니다.
[{{"word": "읊조리다", "surface": "읊조렸다", "level": 3}}]

# 본문
{excerpt}
"""


def parse_candidates(raw: str) -> List[Dict]:
    """LLM 응답에서 후보 목록(JSON 객체 배열)을 꺼낸다. 해석할 수 없으면 빈 목록."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start == -1 or end <= start:
            return []
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:
            return []

    if isinstance(data, dict):
        data = data.get("words", [])
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _to_level(value) -> int:
    """레벨 값을 1~5 정수로 바꾼다. 올바르지 않으면 0."""
    try:
        level = int(value)
    except (TypeError, ValueError):
        return 0
    return level if level in LEVELS else 0


def validate_candidates(candidates: List[Dict], text: str) -> List[Dict]:
    """후보 중 검증을 통과한 것만 {word, level} 로 돌려준다. (입력은 바꾸지 않는다)"""
    seen = set()
    valid = []
    for item in candidates:
        word, surface = item.get("word"), item.get("surface")
        level = _to_level(item.get("level"))
        if not isinstance(word, str) or not isinstance(surface, str) or not level:
            continue
        if not _WORD_PATTERN.match(word) or word in seen:
            continue
        if not surface or surface not in text:
            continue
        seen.add(word)
        valid.append({"word": word, "level": level})
    return valid


def extract_words(llm, text: str, count: int) -> List[Dict]:
    """본문에서 어휘 테스트용 단어를 뽑아 [{word, level}] 로 돌려준다.

    LLM 출력은 매번 달라서 가끔 쓸 수 있는 단어가 하나도 없거나 호출이 일시적으로
    실패한다. 그럴 때 MAX_ATTEMPTS 번까지 다시 시도하고, 끝까지 비면 빈 목록을 준다.
    모든 시도가 예외로 끝나면 마지막 예외를 그대로 던진다.
    """
    prompt = build_extraction_prompt(text, count)
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = llm.invoke(prompt)
        except Exception as e:
            last_error = e
            logger.warning("단어 추출 LLM 호출 실패 (%d/%d): %s", attempt, MAX_ATTEMPTS, e)
            if attempt < MAX_ATTEMPTS:
                time.sleep(ERROR_RETRY_DELAY_SEC)
            continue
        last_error = None
        words = validate_candidates(parse_candidates(response.content), text)[:count]
        if words:
            return words
        logger.warning("단어 추출 결과가 비어 있음 (%d/%d)", attempt, MAX_ATTEMPTS)
    if last_error is not None:
        raise last_error
    return []
