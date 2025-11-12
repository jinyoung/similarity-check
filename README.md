# Text Similarity Checker

OpenAI Embedding 모델을 사용하여 두 텍스트 간의 유사도를 계산하는 웹 애플리케이션입니다.

## 기능

- 두 텍스트 간의 코사인 유사도 계산
- OpenAI text-embedding-3-small 모델 사용
- 실시간 유사도 분석
- 결과 공유 URL 생성
- 직관적이고 아름다운 UI

## 설치 및 실행

### 1. 의존성 설치

```bash
uv pip install -e .
```

또는

```bash
uv sync
```

### 2. 환경 변수 설정

`.env` 파일이 이미 생성되어 있으며 OpenAI API 키가 설정되어 있습니다.

### 3. 애플리케이션 실행

```bash
uv run streamlit run app.py
```

또는

```bash
streamlit run app.py
```

애플리케이션이 기본적으로 `http://localhost:8501`에서 실행됩니다.

## 사용 방법

1. Text 1 필드에 첫 번째 텍스트 입력
2. Text 2 필드에 두 번째 텍스트 입력
3. "Compare" 버튼 클릭
4. 유사도 결과 확인
5. (선택사항) Share URL을 복사하여 결과 공유

## 기술 스택

- **Python**: 프로그래밍 언어
- **Streamlit**: 웹 애플리케이션 프레임워크
- **OpenAI API**: 텍스트 임베딩 생성
- **NumPy**: 벡터 연산
- **python-dotenv**: 환경 변수 관리
- **uv**: 패키지 관리

## 유사도 계산

- **알고리즘**: Cosine Similarity
- **임베딩 모델**: text-embedding-3-small
- **매치 임계값**: 80%

## 주의사항

- `.env` 파일은 절대 Git에 커밋하지 마세요
- OpenAI API 키를 안전하게 보관하세요
- API 사용량에 따라 비용이 발생할 수 있습니다

