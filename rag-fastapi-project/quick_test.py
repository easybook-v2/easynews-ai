"""
간단한 API 테스트
"""

import requests
import json
import time

BASE_URL = "http://localhost:8000"

# 서버가 준비될 때까지 대기
print("서버 준비 확인 중...")
for i in range(10):
    try:
        response = requests.get(f"{BASE_URL}/")
        if response.status_code == 200:
            print("✓ 서버 준비 완료!\n")
            break
    except:
        pass
    time.sleep(1)
else:
    print("❌ 서버 연결 실패")
    exit(1)

# 테스트할 텍스트
test_text = "인공지능은 인간의 학습능력과 추론능력을 인공적으로 구현한 컴퓨터 시스템이다."

print("="*80)
print(f"원문: {test_text}")
print("="*80)

# 레벨 1, 2, 3으로 변환 테스트
for level in [1, 2, 3]:
    print(f"\n[ 레벨 {level} 변환 테스트 ]")

    payload = {
        "text": test_text,
        "target_level": level
    }

    try:
        response = requests.post(
            f"{BASE_URL}/convert",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=60
        )

        if response.status_code == 200:
            result = response.json()
            print(f"✓ 성공! ({result['level_name']})")
            print(f"\n변환 결과:")
            print(result['converted_text'])
        else:
            print(f"❌ 실패: {response.status_code}")
            print(f"에러: {response.text}")

    except Exception as e:
        print(f"❌ 오류: {e}")

    print("-" * 80)

print("\n테스트 완료!")
