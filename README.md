# 2026 Capstone Project — AI 기반 상황 인식 영어 회화 학습 서비스

> **덕성여자대학교 (Duksung Women's University) 2026 캡스톤 디자인 프로젝트**  
> **Repository:** [2kim2/2026_Capstone_project](https://github.com/2kim2/2026_Capstone_project "GitHub 저장소 바로가기")

---

## 1. 프로젝트 소개

사용자의 현재 공간(장소 및 주변 객체)을 시각적으로 인식하여 상황별 맞춤형 영어 회화 연습을 제공하고, 대화 종료 후 **발화 교정(Paraphrase)**, **자연스러운 구어체 번역**, **핵심 어휘 학습 피드백**을 생성하는 AI 백엔드 서버 프로젝트입니다.

* **개발 기간:** `2026.03 ~ 2026.12`
* **소스 코드 브랜치 안내 (Branches)**
  * **Vision Server (공간 및 객체 인식 서버):** [`vision_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project/tree/vision_server "비전 서버 코드 보기")
  * **Feedback Server (영어 회화 교정 및 번역 서버):** [`feedback_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project/tree/feedback_server "피드백 서버 코드 보기")

---

## 2. 개발자 소개 및 역할 분담

| 이름 / GitHub | 담당 파트 | 상세 구현 내용 |
| :--- | :--- | :--- |
| **[@2kim2](https://github.com/2kim2)** | **AI / Backend** | • **Vision Server:** YOLOv8m + OpenCLIP 하이브리드 공간/객체 인식 파이프라인 설계 및 FastAPI 서버 구축<br>• **Feedback Server:** Qwen2.5-3B(4-bit) 기반 4단계 배치 파이프라인(요약·번역·교정·어휘 추출) 및 품질 자동 검증 로직 구현 |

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
    └── vocab_ko.json            # 도메인 특화 영한 단어 사전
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
   * **1단계 (일괄 배치 추론):** 대화 요약, 턴별 구어체 번역, 학습자 발화 교정(Paraphrase), 핵심 어휘 뜻 추출을 프롬프트 길이순으로 정렬하여 동적 배치(`BATCH_SIZE`)로 한 번에 생성합니다.
   * **2단계 (규칙 기반 검증 및 선별 재시도):** 번역 누락, 원문에 없는 수량 추가, 외국어 혼입, 부적절한 높임말("당신" 등)을 정규표현식으로 자동 탐지(`translation_problems`)하고 실패한 항목만 재시도합니다.
   * **3~4단계 (Diff 기반 문법 설명):** `difflib.SequenceMatcher`로 원문과 교정문의 실제 변경 구간(`word_diff`)만 추출해 한국어 설명을 생성합니다.
2. **토큰 레벨 외국 문자 차단 (`LogitsProcessor`)**
   * 추론 단계에서 한글·영어·기본 문장부호 외의 문자(한자, 일본어 등) 토큰 확률을 `-inf`로 마스킹하여 환각 출력을 원천 차단했습니다.
3. **실시간 번역 및 LRU 캐싱 (`/translate`, `/feedback`)**
   * 회화 중 `/translate`로 번역된 결과는 `LRUCache`에 저장되어, 대화 종료 후 `/feedback` 호출 시 중복 연산 없이 즉시 반환됩니다.

---

## 6. 설치 및 실행 방법

### 1) Vision Server 실행 (8000번 포트)
```bash
git clone -b vision_server --single-branch [https://github.com/2kim2/2026_Capstone_project.git](https://github.com/2kim2/2026_Capstone_project.git) vision_server
cd vision_server

pip install fastapi uvicorn torch torchvision ultralytics open-clip-torch pillow opencv-python numpy
uvicorn main:app --host 0.0.0.0 --port 8000
```

### 2) Feedback Server 실행 (8001번 포트)
```bash
git clone -b feedback_server --single-branch [https://github.com/2kim2/2026_Capstone_project.git](https://github.com/2kim2/2026_Capstone_project.git) feedback_server
cd feedback_server

pip install fastapi uvicorn transformers accelerate bitsandbytes spacy wordfreq pydantic
python -m spacy download en_core_web_sm
uvicorn main:app --host 0.0.0.0 --port 8001
```

---

## 7. API 명세

### Vision Server (`http://localhost:8000`)
* `GET /` : 서버 상태 및 GPU(CUDA) 가용 여부 확인
* `POST /analyze` : 단일 이미지 업로드 후 공간(`place`), 신뢰도(`confidence`), 탐지 객체(`objects`) 반환
* `POST /analyze-multiple` : 최대 4장의 이미지를 종합 분석하여 다수결 기반 최종 공간 및 히스토리 반환

### Feedback Server (`http://localhost:8001`)
* `POST /translate` : 회화 진행 중 단일 발화를 실시간 번역하고 결과를 LRU 캐시에 저장
* `POST /feedback` : 전체 대화 내역(`conversation`)을 분석하여 요약, 턴별 번역, 학습자 발화 교정·설명, 전체 단어장 반환

---

## 8. 트러블슈팅 및 최적화 포인트 (Debug & Optimization)

* **GPU OOM(메모리 부족) 자동 복구:** 배치 추론(`_generate_chunk`) 중 `torch.cuda.OutOfMemoryError` 발생 시 캐시를 비우고 배치 크기를 절반으로 분할 재실행하도록 구현했습니다.
* **추론 속도 개선:** Vision Server에서는 서버 기동 시 텍스트 임베딩(`clip_text_features`)을 사전 캐싱하고, Feedback Server에서는 모델 웜업(`WARMUP`) 및 LRU 캐시를 적용해 초기 지연 시간을 최소화했습니다.
* **동시성 제어:** 단일 GPU 환경에서 다중 요청 충돌을 방지하기 위해 `threading.Lock` 및 FastAPI `run_in_threadpool`을 적용했습니다.
