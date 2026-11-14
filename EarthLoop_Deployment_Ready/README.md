# EarthLoop — 스마트건설캡스톤 (웹 배포용)

A·B·C 상자 운반 계획 기능을 기존 토공 분석 프로그램에 추가한 교육용 Streamlit 시제품입니다.

**정확성 유의:** `demo/`의 CSV는 만들어진 가상 예제이며 실측 데이터가 아닙니다. 업로드한 3D 스캔의 크기/좌표 정합을 검증하지 않고 계산한 수량을 토공 실측 결과나 실제 비용이라고 발표하지 마세요. 기본 `다음 작업 추천`은 학습 AI가 아닌 규칙 기반이고, A·B·C 배분은 선형계획법입니다.

## 누구나 링크로 접속하게 배포

1. [GitHub](https://github.com/)에 로그인하고 `New repository`를 생성합니다 (예: `earthloop-capstone`). 처음에는 접근 권한을 충분히 고려하세요.
2. ZIP을 압축 해제하고 **이 폴더 안의 내용물**을 GitHub 저장소 최상위에 업로드합니다 (`app.py`, `engine.py`, `requirements.txt`, `demo/`, `tests/`, `README.md`). ZIP 파일 하나만 올리면 동작하지 않습니다.
3. [Streamlit Community Cloud](https://share.streamlit.io/)에 GitHub 계정으로 로그인합니다.
4. `Create app` → `Yup, I have an app`을 선택한 뒤 저장소를 선택합니다. Branch는 `main`, main file path는 `app.py`로 지정합니다.
5. `Advanced settings`에서 Python 버전은 **3.12**를 선택합니다. `Deploy`를 눌러 배포합니다.
6. 실제로 배포된 `https://...streamlit.app` 주소를 공유하면 됩니다. 이 주소는 배포 후에 생성되며 이 ZIP 자체에는 포함되어 있지 않습니다.

## 집·학교 컴퓨터에서 직접 실행 (배포 전 점검)

```powershell
py -3.12 -m pip install -r requirements.txt
py -3.12 -m streamlit run app.py
```

## 웹에서 사용 시 알아둘 점

- `예제로 바로 시작`: `demo`의 **가상 예제**를 이용해 기능 확인
- `아이폰 스캔 파일 업로드`: 최초/현재 2개 필수; 계획 및 검증 자료는 옵션
- `A·B·C 운반 계획`: 스캔의 상자 자동 인식 기능이 **아님**. 상자별 검증된 순 남는 흙(+)·부족한 흙(-) 리터와 운반거리 입력
- **Gaussian Splat PLY**는 일반적인 지반 Mesh와 다릅니다. 정확한 체적 분석을 위해서는 표면 Mesh 및 기준점 정합이 필요합니다.
- 업로드한 파일은 클라우드 서버에서 처리됩니다. 공개 사이트에는 개인정보·민감한 현장 자료를 올리지 마세요. GitHub에도 실험 원본과 API 키를 올리지 마세요.
- 각 사용자의 업로드와 현재 설정은 영구 저장을 전제로 하지 않습니다. 필요한 결과는 CSV/JSON으로 내려받으세요.
- 선택적 OpenAI API 설명 기능은 별도의 유효한 API 키와 과금이 필요할 수 있습니다. 무료 핵심 운반배분/비용 계산은 외부 API 없이 사용할 수 있습니다.

## 소스 구성

- `app.py`: Streamlit 사용자 화면
- `engine.py`: 스캔 격자/토공량/토공비/상자간 운반 배분
- `requirements.txt`: Python 의존성
- `demo/`: 실제 측정이 아닌 **가상 데이터**
- `tests/`: A·B·C 운반 배분 계산 테스트

공식 배포 설명: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
