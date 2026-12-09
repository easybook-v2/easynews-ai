"""/convert 의 한도 초과(429) 처리 단위 테스트 (LLM 호출 없음).

실행: python -m unittest test_convert_rate_limit -v
"""
import unittest
from unittest import mock

import httpx
from fastapi.testclient import TestClient
from openai import RateLimitError

import main


def _rate_limit_error() -> RateLimitError:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response = httpx.Response(429, request=request)
    return RateLimitError("quota exceeded", response=response, body=None)


class ConvertRateLimitTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(main.app)
        self.payload = {"text": "한 페이지 분량의 본문", "target_level": 2}

    def _post_with_rag(self, rag):
        with mock.patch.object(main, "get_rag", return_value=rag):
            return self.client.post("/convert", json=self.payload)

    def test_returns_429_when_provider_rate_limits(self):
        rag = mock.Mock()
        rag.convert_text.side_effect = _rate_limit_error()

        response = self._post_with_rag(rag)

        self.assertEqual(response.status_code, 429)

    def test_returns_500_for_other_failures(self):
        rag = mock.Mock()
        rag.convert_text.side_effect = RuntimeError("boom")

        response = self._post_with_rag(rag)

        self.assertEqual(response.status_code, 500)

    def test_returns_converted_text_on_success(self):
        rag = mock.Mock()
        rag.convert_text.return_value = "쉬운 문장"

        response = self._post_with_rag(rag)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["converted_text"], "쉬운 문장")


if __name__ == "__main__":
    unittest.main()
