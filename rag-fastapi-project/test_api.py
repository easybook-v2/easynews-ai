"""
API 테스트 스크립트

이 스크립트는 난이도 변환 API를 테스트합니다.
서버가 실행 중이어야 합니다: uvicorn main:app --reload
"""

import requests
import json


BASE_URL = "http://localhost:8000"


def test_root():
    """루트 엔드포인트 테스트"""
    print("\n" + "="*80)
    print("1. 루트 엔드포인트 테스트")
    print("="*80)

    response = requests.get(f"{BASE_URL}/")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")


def test_get_all_levels():
    """모든 난이도 레벨 정보 조회 테스트"""
    print("\n" + "="*80)
    print("2. 모든 난이도 레벨 정보 조회")
    print("="*80)

    response = requests.get(f"{BASE_URL}/levels")
    print(f"Status Code: {response.status_code}")

    levels = response.json()
    for level in levels:
        print(f"\n레벨 {level['level']}: {level['name']}")
        print(f"  설명: {level['description']}")
        print(f"  특징:")
        for feature in level['features']:
            print(f"    - {feature}")


def test_get_specific_level(level: int):
    """특정 난이도 레벨 정보 조회 테스트"""
    print("\n" + "="*80)
    print(f"3. 레벨 {level} 정보 조회")
    print("="*80)

    response = requests.get(f"{BASE_URL}/levels/{level}")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2, ensure_ascii=False)}")


def test_conversion(text: str, target_level: int):
    """텍스트 난이도 변환 테스트"""
    print("\n" + "="*80)
    print(f"4. 텍스트 난이도 변환 테스트 (레벨 {target_level})")
    print("="*80)

    payload = {
        "text": text,
        "target_level": target_level
    }

    print(f"\n[원본 텍스트]")
    print(text)
    print(f"\n[목표 난이도: {target_level}단계]")
    print("변환 중...\n")

    response = requests.post(
        f"{BASE_URL}/convert",
        json=payload,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code == 200:
        result = response.json()
        print(f"✓ 변환 성공!")
        print(f"\n[변환된 텍스트 - {result['level_name']}]")
        print(result['converted_text'])
    else:
        print(f"✗ 변환 실패: {response.status_code}")
        print(f"에러: {response.json()}")


def run_all_tests():
    """모든 테스트 실행"""
    print("\n" + "="*80)
    print("EasyBook AI - 난이도 변환 API 테스트 시작")
    print("="*80)

    try:
        # 1. 루트 엔드포인트
        test_root()

        # 2. 모든 레벨 정보 조회
        test_get_all_levels()

        # 3. 특정 레벨 정보 조회
        test_get_specific_level(2)

        # 4. 텍스트 변환 테스트
        test_text = """
        인공지능은 인간의 학습능력, 추론능력, 지각능력을 인공적으로 구현한 컴퓨터 시스템이다.
        최근 딥러닝 기술의 발전으로 이미지 인식, 자연어 처리, 음성 인식 등 다양한 분야에서
        괄목할 만한 성과를 거두고 있다. 특히 대규모 언어 모델은 복잡한 텍스트를 이해하고
        생성하는 능력을 보여주며, 인간과 유사한 수준의 대화가 가능해졌다.
        """.strip()

        # 각 레벨로 변환 테스트
        for level in [1, 2, 3]:
            test_conversion(test_text, level)

        print("\n" + "="*80)
        print("모든 테스트 완료!")
        print("="*80)

    except requests.exceptions.ConnectionError:
        print("\n❌ 서버에 연결할 수 없습니다.")
        print("서버가 실행 중인지 확인하세요: uvicorn main:app --reload")
    except Exception as e:
        print(f"\n❌ 테스트 중 오류 발생: {e}")


if __name__ == "__main__":
    run_all_tests()
