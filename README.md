# Feedback Server — AI 영어 회화 분석 및 실시간 번역 서버

> **소속 프로젝트:** [2026 Capstone Project (2kim2/2026_Capstone_project)](https://github.com/2kim2/2026_Capstone_project)  
> **브랜치:** `feedback_server` (Port: `8001`)

경량 로컬 LLM(`Qwen2.5-3B`, 4-bit 양자화)과 하이브리드 NLP 파이프라인을 결합하여, 영어 회화 진행 중 **실시간 구어체 번역**을 제공하고 대화 종료 후 **대화 요약, 발화 교정(Paraphrase), Diff 기반 문법 설명, 문맥 맞춤형 핵심 어휘장**을 생성하는 FastAPI 백엔드 서버입니다.

---

## 1. 파일 구조 (Directory Structure)

```text
feedback_server/
├── main.py                  # FastAPI 엔드포인트 (/translate, /feedback) 및 4단계 배치 추론 파이프라인
├── build_vocab.py           # Wiktionary(Kaikki) JSONL 기반 범용 영한 사전 생성 스크립트
├── vocab_ko.json            # 상황별 회화 특화 영한 핵심 어휘·다의어 사전 (약 300개, 최우선 적용)
├── vocab_wiktionary.json    # build_vocab.py로 빌드된 범용 영한 다의어 사전 (선택/자동 로드)
└── .gitignore               # 모델 가중치(qwen2.5_3b/), 학습/캐시 파일 제외 설정
```

---

## 2. 기술 스택 (Tech Stack)

| 구분 | 기술 및 라이브러리 | 적용 목적 |
| :--- | :--- | :--- |
| **Web / API** | `FastAPI`, `Uvicorn`, `Pydantic` | 비동기 REST API 서버 구축 및 요청/응답 스키마 검증 |
| **LLM Inference** | `PyTorch`, `Transformers`, `BitsAndBytes` | `Qwen2.5-3B` 4-bit NF4 양자화 추론 및 GPU 메모리 최적화 |
| **NLP / Vocab** | `spaCy (en_core_web_sm)`, `wordfreq`, `difflib` | 의존구문·품사 분석 기반 어휘 추출, Zipf 빈도 필터링, 단어 단위 변경점(Diff) 추출 |

---

## 3. 핵심 아키텍처 및 파이프라인 (`main.py`)

### ① 4단계 배치 추론 및 자가 검증 파이프라인 (`run_pipeline`)
대화 종료 후 `/feedback` 요청이 들어오면 단일 턴씩 순차 추론하지 않고, 모든 작업을 프롬프트 길이순으로 정렬하여 동적 배치(`BATCH_SIZE=8`)로 묶어 처리합니다.

1. **1단계 — 일괄 배치 생성 (Batch Generation)**
   * **대화 요약 (`summary`):** 전체 대화의 핵심 주제를 1~2문장 한국어로 요약합니다.
   * **턴별 구어체 번역 (`translate`):** 회화 중 `/translate` 캐시에 없는 발화만 선별해 직역이 아닌 자연스러운 한국어 구어체로 번역합니다.
   * **학습자 발화 교정 (`paraphrase`):** 학습자의 영어 발화 중 문법 오류나 부자연스러운 표현을 원어민 수준으로 교정합니다. (이미 자연스러운 문장은 `"NONE"`으로 판별해 불필요한 수정을 방지)
   * **어휘 뜻 및 다의어 선택 (`meaning` / `sense`):** 사전 미등록 단어의 뜻을 생성하고, 다의어의 경우 문맥에 맞는 뜻 하나를 선택합니다.
2. **2단계 — 규칙 기반 품질 검증 및 선별 재시도 (`translation_problems`, `paraphrase_problem`)**
   * 생성 결과에서 **번역 누락, 원문에 없는 수량 추가, 외국어 혼입, 부적절한 높임말("당신", 화자 자기 높임 등)**을 정규표현식으로 자동 탐지하고, 결함이 발견된 항목만 선별하여 재생성합니다.
3. **3~4단계 — Diff 기반 문법 교정 설명 (`word_diff` & `explain`)**
   * `difflib.SequenceMatcher`로 원문과 교정문의 실제 변경 구간만 추출한 뒤 한국어 문법·표현 설명을 생성하며, 설명 내에 영어가 혼입될 경우 자동 재시도합니다.

### ② 상황별 3단 하이브리드 어휘 파이프라인 (`vocab_ko.json` & `build_vocab.py`)
`spaCy` 품사/의존구문 분석과 `wordfreq`(Zipf 빈도)를 결합해 복합명사·구동사·핵심 단어를 추출한 뒤, 다음 우선순위로 뜻을 매핑합니다.

1. **도메인 용어집 (`GLOSSARY`)** — 코드 내 고정 매핑 최우선 적용
2. **상황별 특화 사전 (`vocab_ko.json`)** — 카페·식당, 공항·호텔, 길 찾기, 공원·날씨, 병원·약국, 면접·직장 등 실생활 회화 시나리오 핵심 어휘 약 300개 직접 구축
3. **범용 위키낱말사전 (`vocab_wiktionary.json`)** — `build_vocab.py`로 Kaikki(Wiktionary) 영어 사전 데이터에서 품사(`KEEP_POS`), Zipf 빈도(`min-zipf`), 비속어/깨진 문자열 필터링을 거쳐 최대 3개의 뜻을 추출한 대용량 보조 사전
4. **LLM 문맥 선택 (`sense_job`) & 실시간 생성** — `"pet": "쓰다듬다, 반려동물"`처럼 쉼표로 구분된 다의어가 매칭되면 LLM이 대화 문맥을 보고 가장 적절한 뜻 1개를 선택하며, 사전에 없는 단어는 LLM이 직접 뜻을 추론합니다.

### ③ 토큰 레벨 외국 문자 차단 (`LogitsProcessor`)
* 경량 다국어 LLM 특유의 한자·일본어 등 외국 문자 환각 출력을 원천 차단하기 위해, 추론 시 토큰 확률 분포(`scores`)에서 **한글·영어·숫자·기본 문장부호 외의 토큰 로그 확률을 `-inf`로 마스킹**합니다.

---

## 4. 설치 및 실행 방법

### 1) 의존성 패키지 설치
```bash
pip install fastapi uvicorn torch transformers accelerate bitsandbytes spacy wordfreq pydantic requests
python -m spacy download en_core_web_sm
```

### 2) 사전 데이터 준비
* `vocab_ko.json`은 저장소에 기본 포함되어 있습니다.
* 대용량 범용 사전(`vocab_wiktionary.json`)을 생성하려면 아래 스크립트를 실행합니다.
```bash
python build_vocab.py --max-senses 3 --min-zipf 2.0
```

### 3) 서버 실행 (8001번 포트)
```bash
uvicorn main:app --host 0.0.0.0 --port 8001
```

---

## 5. API 명세

### ① `POST /translate` (대화 중 실시간 단일 발화 번역)
회화 진행 중 한 문장씩 번역 요청을 처리하며, 결과를 `TRANSLATION_CACHE`(LRU 캐시)에 저장해 대화 종료 후 `/feedback` 호출 시 중복 연산을 생략합니다.

* **Request Body**
```json
{
  "text": "I'd like to get an iced americano to go, please."
}
```
* **Response Body**
```json
{
  "translation": "아이스 아메리카노 포장해서 가져갈게요."
}
```

### ② `POST /feedback` (대화 종료 후 종합 학습 피드백 생성)
전체 대화 내역(`conversation`)을 분석하여 요약, 턴별 번역, 학습자 발화 교정 및 설명, 전체 핵심 단어장을 반환합니다.

* **Request Body**
```json
{
  "conversation": [
    { "speaker": "ai", "text": "Hi! What can I get started for you today?" },
    { "speaker": "user", "text": "I want iced latte and one croissant, please." }
  ]
}
```
* **Response Body**
```json
{
  "summary": "카페에서 아이스 라떼와 크루아상을 주문하는 대화입니다.",
  "turns": [
    {
      "speaker": "ai",
      "text": "Hi! What can I get started for you today?",
      "translation": "안녕하세요! 오늘 어떤 메뉴로 준비해 드릴까요?"
    },
    {
      "speaker": "user",
      "text": "I want iced latte and one croissant, please.",
      "translation": "아이스 라떼 한 잔이랑 크루아상 하나 주세요.",
      "correction": {
        "paraphrase": "I'd like an iced latte and a croissant, please.",
        "explanation": "주문할 때는 'I want'보다 'I'd like'를 사용하면 훨씬 공손하고 자연스러운 표현이 됩니다."
      }
    }
  ],
  "vocabulary": [
    { "word": "croissant", "meaning": "크루아상" }
  ]
}
```

---

## 6. 성능 최적화 및 트러블슈팅

* **GPU OOM(메모리 부족) 자동 복구:** 배치 추론(`_generate_chunk`) 중 `torch.cuda.OutOfMemoryError`가 발생하면 `torch.cuda.empty_cache()` 실행 후 현재 배치 크기를 절반으로 분할해 자동으로 재추론합니다.
* **초기 지연 시간(Cold Start) 제거:** 서버 기동(`lifespan`) 시 더미 프롬프트로 모델 웜업(`WARMUP`)을 수행하여 첫 번째 사용자 요청의 지연 시간을 최소화했습니다.
* **동시성 제어 및 캐싱:** 단일 GPU 환경에서 다중 요청 충돌을 방지하기 위해 `threading.Lock`과 `run_in_threadpool`을 적용했으며, 번역 및 어휘 뜻 조회에 `LRUCache`를 도입해 반복 연산을 제거했습니다.
