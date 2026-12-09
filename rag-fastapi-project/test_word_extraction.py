"""word_extraction 단위 테스트 (LLM 호출 없음).

실행: python -m unittest test_word_extraction -v
"""
import unittest
from unittest import mock

from word_extraction import (
    ERROR_RETRY_DELAY_SEC,
    MAX_ATTEMPTS,
    build_extraction_prompt,
    extract_words,
    parse_candidates,
    validate_candidates,
)

TEXT = "그는 낮은 목소리로 시를 읊조렸다. 권세와 부귀를 한탄하며 고뇌에 빠졌다."


class ParseCandidatesTest(unittest.TestCase):
    def test_parses_plain_json_array(self):
        raw = '[{"word": "한탄", "surface": "한탄", "level": 3}]'
        self.assertEqual(parse_candidates(raw), [{"word": "한탄", "surface": "한탄", "level": 3}])

    def test_strips_markdown_code_fence(self):
        raw = '```json\n[{"word": "한탄", "surface": "한탄", "level": 3}]\n```'
        self.assertEqual(len(parse_candidates(raw)), 1)

    def test_accepts_object_wrapping_the_array(self):
        raw = '{"words": [{"word": "한탄", "surface": "한탄", "level": 3}]}'
        self.assertEqual(len(parse_candidates(raw)), 1)

    def test_returns_empty_list_for_garbage(self):
        self.assertEqual(parse_candidates("죄송합니다, 추출할 수 없습니다."), [])

    def test_ignores_non_object_items(self):
        self.assertEqual(parse_candidates('["한탄", 3, null]'), [])


class ValidateCandidatesTest(unittest.TestCase):
    def test_keeps_word_whose_surface_form_is_in_text(self):
        candidates = [{"word": "읊조리다", "surface": "읊조렸다", "level": 3}]
        self.assertEqual(validate_candidates(candidates, TEXT), [{"word": "읊조리다", "level": 3}])

    def test_drops_word_not_found_in_text(self):
        candidates = [{"word": "각설하다", "surface": "각설하고", "level": 4}]
        self.assertEqual(validate_candidates(candidates, TEXT), [])

    def test_drops_invalid_level(self):
        candidates = [
            {"word": "한탄", "surface": "한탄", "level": 0},
            {"word": "고뇌", "surface": "고뇌", "level": 6},
            {"word": "권세", "surface": "권세", "level": "높음"},
        ]
        self.assertEqual(validate_candidates(candidates, TEXT), [])

    def test_coerces_numeric_string_level(self):
        candidates = [{"word": "한탄", "surface": "한탄", "level": "3"}]
        self.assertEqual(validate_candidates(candidates, TEXT), [{"word": "한탄", "level": 3}])

    def test_drops_words_that_are_not_plain_hangul(self):
        candidates = [
            {"word": "시(詩)", "surface": "시", "level": 2},
            {"word": "한", "surface": "한", "level": 1},       # 한 글자
            {"word": "한탄 하다", "surface": "한탄", "level": 3},  # 공백 포함
        ]
        self.assertEqual(validate_candidates(candidates, TEXT), [])

    def test_removes_duplicates_keeping_first(self):
        candidates = [
            {"word": "한탄", "surface": "한탄", "level": 3},
            {"word": "한탄", "surface": "한탄", "level": 4},
        ]
        self.assertEqual(validate_candidates(candidates, TEXT), [{"word": "한탄", "level": 3}])

    def test_drops_item_with_missing_fields(self):
        self.assertEqual(validate_candidates([{"word": "한탄"}], TEXT), [])


class PromptTest(unittest.TestCase):
    def test_prompt_contains_text_count_and_level_rules(self):
        prompt = build_extraction_prompt(TEXT, 25)
        self.assertIn(TEXT, prompt)
        self.assertIn("25", prompt)
        self.assertIn("surface", prompt)
        for level in range(1, 6):
            self.assertIn(f"레벨 {level}", prompt)

    def test_prompt_truncates_very_long_text(self):
        prompt = build_extraction_prompt("가" * 50000, 10)
        self.assertLess(len(prompt), 20000)


class _FakeResponse:
    def __init__(self, content):
        self.content = content


class _FakeLlm:
    """호출할 때마다 outputs 를 순서대로 꺼내 준다. 예외 객체면 던진다. 마지막 값은 반복된다."""

    def __init__(self, *outputs):
        self._outputs = list(outputs)
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        output = self._outputs.pop(0) if len(self._outputs) > 1 else self._outputs[0]
        if isinstance(output, Exception):
            raise output
        return _FakeResponse(output)


class ExtractWordsTest(unittest.TestCase):
    def test_returns_only_validated_words_limited_to_count(self):
        llm = _FakeLlm(
            '[{"word":"한탄","surface":"한탄","level":3},'
            '{"word":"권세","surface":"권세","level":4},'
            '{"word":"지어낸말","surface":"지어낸말","level":2}]'
        )
        words = extract_words(llm, TEXT, count=2)
        self.assertEqual(words, [{"word": "한탄", "level": 3}, {"word": "권세", "level": 4}])
        self.assertEqual(len(llm.prompts), 1)

    def test_returns_empty_list_when_llm_output_is_unusable(self):
        llm = _FakeLlm("모르겠습니다")
        self.assertEqual(extract_words(llm, TEXT, count=5), [])
        self.assertEqual(len(llm.prompts), MAX_ATTEMPTS)  # 끝까지 비면 재시도 후 빈 목록

    def test_retries_when_first_attempt_yields_no_valid_words(self):
        llm = _FakeLlm("모르겠습니다", '[{"word":"한탄","surface":"한탄","level":3}]')
        self.assertEqual(extract_words(llm, TEXT, count=5), [{"word": "한탄", "level": 3}])
        self.assertEqual(len(llm.prompts), 2)

    @mock.patch("word_extraction.time.sleep")
    def test_retries_when_llm_call_fails_transiently(self, sleep):
        llm = _FakeLlm(RuntimeError("429"), '[{"word":"한탄","surface":"한탄","level":3}]')
        self.assertEqual(extract_words(llm, TEXT, count=5), [{"word": "한탄", "level": 3}])
        sleep.assert_called_once_with(ERROR_RETRY_DELAY_SEC)  # 오류 뒤에는 잠깐 기다린다

    @mock.patch("word_extraction.time.sleep")
    def test_does_not_wait_when_output_is_merely_empty(self, sleep):
        llm = _FakeLlm("모르겠습니다", '[{"word":"한탄","surface":"한탄","level":3}]')
        extract_words(llm, TEXT, count=5)
        sleep.assert_not_called()

    @mock.patch("word_extraction.time.sleep")
    def test_raises_when_every_attempt_fails(self, sleep):
        llm = _FakeLlm(RuntimeError("down"))
        with self.assertRaises(RuntimeError):
            extract_words(llm, TEXT, count=5)
        self.assertEqual(len(llm.prompts), MAX_ATTEMPTS)
        self.assertEqual(sleep.call_count, MAX_ATTEMPTS - 1)  # 마지막 실패 뒤에는 기다리지 않는다


if __name__ == "__main__":
    unittest.main()
