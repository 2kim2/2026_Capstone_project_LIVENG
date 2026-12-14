# LIVENG - AI 기반 상황 인식 영어 회화 학습 서비스

> **덕성여자대학교 (Duksung Women's University) 2026 캡스톤 디자인 프로젝트**<br>
> **팀 네박자** (김유나 · 남유정 · 이이솔 · 조수연)

---

## 1. 프로젝트 소개

**LIVENG (Live English Everywhere)**는 **"학습자가 서 있는 곳이 곧 학습 시나리오가 된다"**는 기획 아래 개발된 **카메라 기반 공간 인식 AI 영어 회화 학습 앱**입니다.

스마트폰 카메라로 현재 위치한 공간의 네 방향(앞·오른쪽·뒤·왼쪽)을 촬영하면 **YOLOv8m과 OpenCLIP 하이브리드 비전 모델**이 장소(24개 공간)와 주변 사물을 판별하고, 그 장소에서 실제로 겪는 상황극(62개 주제)을 즉시 추천하여 AI와 실시간 음성 롤플레이를 진행할 수 있도록 돕습니다. 또한 화면 속 사물을 터치해 관련 영어 표현 3가지를 바로 학습하고, 대화 종료 후에는 구어체 번역·문법 교정·핵심 어휘 리포트를 통해 스스로 복습할 수 있습니다.

- **개발 기간:** `2026.03 ~ 2026.12`
- **전체 프로젝트 레포지토리 구성**
  - **Frontend (모바일 앱):** [yoojeong429/liveng-front-end](https://github.com/yoojeong429/liveng-front-end)
  - **Backend Server (메인 백엔드):** [amy257321-sudo](https://github.com/amy257321-sudo)
  - **AI LLM Conversation Server (대화 및 사물 표현 서버):** [amianewbie/LIVENG](https://github.com/amianewbie/LIVENG)
  - **AI Vision & Feedback Server (현재 저장소):** [2kim2/2026_Capstone_project_LIVENG](https://github.com/2kim2/2026_Capstone_project_LIVENG)
    - **Vision Server (공간 및 객체 인식 서버):** [`vision_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project_LIVENG/tree/vision_server)
    - **Feedback Server (영어 회화 교정 및 번역 서버):** [`feedback_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project_LIVENG/tree/feedback_server)

---
# LIVENG - AI 기반 상황 인식 영어 회화 학습 서비스

> **덕성여자대학교 (Duksung Women's University) 2026 캡스톤 디자인 프로젝트**<br>
> **팀 네박자**

---

## 1. 프로젝트 소개

사용자의 현재 공간(장소 및 주변 객체)을 시각적으로 인식하여 상황별 맞춤형 영어 회화 연습을 제공하고, 대화 종료 후 **발화 교정(Paraphrase)**, **자연스러운 구어체 번역**, **핵심 어휘 학습 피드백**을 생성하는 AI 백엔드 서버 프로젝트입니다.

* **개발 기간:** `2026.03 ~ 2026.12`
* **소스 코드 브랜치 안내 (Branches)**
  * **Vision Server (공간 및 객체 인식 서버):** [`vision_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project_LIVENG/tree/vision_server)
  * **Feedback Server (영어 회화 교정 및 번역 서버):** [`feedback_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project_LIVENG/tree/feedback_server)

---

## 2. 개발자 소개 및 역할 분담

| 이름 / GitHub | 담당 파트 | 상세 구현 내용 |
| :--- | :--- | :--- |
| **김유나([@2kim2](https://github.com/2kim2/2026_Capstone_project_LIVENG))** | **AI (Vision/Feedback)** | • **Vision Server:** 공간 및 객체 인식 AI 서버 구축<br>• **Feedback Server:** 회화 피드백 및 실시간 번역 AI 서버 구축 |
| **조수연([@amianewbie](https://github.com/amianewbie/LIVENG))** | **AI (LLM Conversation)** | • 상황별 맞춤형 실시간 AI 영어 회화 대화 서버 설계 및 구현 |
| **이이솔([@amy257321-sudo](https://github.com/amy257321-sudo))** | **Backend** | • 사용자 인증, 대화 세션 및 학습 데이터 관리, AI 서버 연동 메인 백엔드 API 구축 |
| **남유정([@yoojeong429](https://github.com/yoojeong429/liveng-front-end))** | **Frontend** | • 카메라 촬영 및 실시간 음성/텍스트 영어 회화, 피드백 리포트 UI/UX 개발 |

---

## 3. 개발 환경 및 기술 스택

### 개발 환경 (Environment)
* **OS:** Windows / Linux (Ubuntu)
* **Language:** Python 3.10+
* **Hardware / Acceleration:** NVIDIA GPU (CUDA, 4-bit NF4 Quantization)

### 기술 스택 (Tech Stack)
* **Web Framework:** `FastAPI`, `Uvicorn`, `Pydantic`
* **Vision AI:** `PyTorch`, `Ultralytics (YOLOv8m)`, `OpenCLIP (ViT-B-32)`, `OpenCV`, `Pillow`
* **LLM & NLP:** `HuggingFace Transformers`, `BitsAndBytes (4-bit)`, `Qwen2.5-3B`, `spaCy (en_core_web_sm)`, `wordfreq`

---

## 4. 프로젝트 아키텍처 및 폴더 구조

본 레포지토리는 기능별 독립 운영을 위해 두 개의 서버가 각각의 브랜치로 구성되어 있습니다.

```text
2026_Capstone_project
├── [branch: vision_server]       # 공간 및 객체 인식 AI 서버 (Port: 8000)
│   ├── main.py                  # FastAPI 엔드포인트 (/analyze, /analyze-multiple) 및 하이브리드 판별 로직
│   ├── clip_estimator.py        # OpenCLIP (ViT-B-32) 기반 제로샷(Zero-shot) 공간 분류 모듈
│   └── place_estimator.py       # YOLOv8 객체 탐지 결과 기반 가중치 공간 추론 모듈
│
└── [branch: feedback_server]     # 영어 회화 피드백 및 번역 AI 서버 (Port: 8001)
    ├── main.py                  # FastAPI 엔드포인트 (/feedback, /translate) 및 4단계 배치 파이프라인
    ├── build_vocab.py           # Wiktionary(Kaikki) JSONL 기반 영한 단어 사전(vocab_wiktionary.json) 생성 스크립트
    ├── vocab_ko.json            # 상황별 회화 특화 영한 핵심 어휘·다의어 사전 (약 300개, 최우선 적용)
    └── vocab_wiktionary.json    # build_vocab.py로 빌드된 범용 영한 다의어 사전
```

---

## 5. 주요 기능

### ① Vision Server (`vision_server` 브랜치)
1. **YOLO + OpenCLIP 하이브리드 공간 판별 (`estimate_place_hybrid`)**
   * **1차 판별 (YOLOv8m):** 이미지 내 주요 객체를 탐지하고 가중치 합산 점수(`YOLO_PLACE_THRESHOLD`) 및 1·2위 점수 격차(`margin`)로 공간을 추론합니다.
   * **2차 교차 검증 (OpenCLIP):** 객체만으로 구분이 모호한 공간(강의실, 전시장, 지하철역, 약국 등 24개 클래스)을 이미지-텍스트 코사인 유사도로 교차 검증하여 정확도를 높입니다.
2. **다중 이미지 다수결 추론 (`/analyze-multiple`)**
   * 최대 4장의 이미지를 종합 분석한 뒤 다수결 투표(동표 시 신뢰도 합산 우선)를 수행해 단일 프레임의 오인식을 방지합니다.

### ② Feedback Server (`feedback_server` 브랜치)
1. **4단계 배치 파이프라인 (`run_pipeline`) 및 자가 검증·재시도**
   * **1단계 (일괄 배치 추론):** 대화 요약, 턴별 구어체 번역, 학습자 발화 교정(Paraphrase), 핵심 어휘 뜻 추출 및 다의어 문맥 선택을 프롬프트 길이순으로 정렬하여 동적 배치(`BATCH_SIZE`)로 한 번에 생성합니다.
   * **2단계 (규칙 기반 검증 및 선별 재시도):** 번역 누락, 원문에 없는 수량 추가, 외국어 혼입, 부적절한 높임말("당신" 등)을 정규표현식으로 자동 탐지(`translation_problems`)하고 실패한 항목만 재시도합니다.
   * **3~4단계 (Diff 기반 문법 설명):** `difflib.SequenceMatcher`로 원문과 교정문의 실제 변경 구간(`word_diff`)만 추출해 한국어 설명을 생성합니다.
2. **상황별 특화 사전 및 문맥 기반 다의어 선택 (`vocab_ko.json` & `build_vocab.py`)**
   * 카페·식당, 공항·호텔, 길 찾기, 공원·날씨, 병원·약국, 면접·직장 등 실생활 시나리오의 핵심 어휘·구동사 약 300개를 직접 구축(`vocab_ko.json`)하고, 외연 확장을 위해 Wiktionary 기반 대용량 사전 생성기(`build_vocab.py`)를 함께 구현했습니다.
   * `GLOSSARY` → `vocab_ko.json` → `vocab_wiktionary.json` 순으로 조회하며, `"pet": "쓰다듬다, 반려동물"`처럼 다중 의미가 정의된 어휘는 `sense_job`을 통해 문맥에 맞는 뜻 하나를 자동 선택합니다.
3. **토큰 레벨 외국 문자 차단 (`LogitsProcessor`) & LRU 캐싱**
   * 추론 단계에서 한글·영어·기본 문장부호 외의 문자 토큰 확률을 `-inf`로 마스킹하여 환각 출력을 방지하고, `/translate` 결과를 `LRUCache`에 저장해 `/feedback` 응답 속도를 극대화했습니다.


