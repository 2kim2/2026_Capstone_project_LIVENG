# 2026_Capstone_project
Duksung Women's University _ 2026 캡스톤 프로젝트
팀 네박자

> **덕성여자대학교 (Duksung Women's University) 2026 캡스톤 디자인 프로젝트**  
> **Repository:** [2kim2/2026_Capstone_project](https://github.com/2kim2/2026_Capstone_project)

현재 공간(장소 및 주변 객체)을 시각적으로 인식하여 상황별 맞춤형 영어 회화 연습을 제공하고, 대화 종료 후 발화 교정(Paraphrase), 자연스러운 구어체 번역, 핵심 어휘 학습 피드백을 생성하는 AI 백엔드 서버 레포지토리입니다.

---

## 소스 코드 브랜치 안내 (Branches)

본 레포지토리는 기능별 독립 서버 구성을 위해 각 서버의 소스 코드가 **개별 브랜치**에 분리되어 있습니다. 아래 링크를 클릭하면 해당 서버의 전체 코드로 바로 이동합니다.

* **Vision Server (공간 및 객체 인식 서버):** [`vision_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project/tree/vision_server)
  * `main.py` : FastAPI 엔드포인트 (`/analyze`, `/analyze-multiple`) 및 하이브리드 판별 로직
  * `clip_estimator.py` : OpenCLIP (`ViT-B-32`) 기반 제로샷(Zero-shot) 공간 분류 모듈
  * `place_estimator.py` : YOLOv8 객체 탐지 결과 기반 가중치 공간 추론 모듈
* **Feedback Server (영어 회화 피드백 및 번역 서버):** [`feedback_server` 브랜치 바로가기](https://github.com/2kim2/2026_Capstone_project/tree/feedback_server)
  * `main.py` : FastAPI 엔드포인트 (`/feedback`, `/translate`) 및 4단계 배치 파이프라인
  * `vocab_ko.json` : 도메인 특화 영한 단어 사전

---

## 1. Vision Server ([`vision_server` 브랜치](https://github.com/2kim2/2026_Capstone_project/tree/vision_server))

단일 모델의 한계를 보완하기 위해 **객체 탐지(Object Detection)**와 **시각-언어 임베딩(Vision-Language Model)**을 결합한 하이브리드 공간 판별 파이프라인을 구현했습니다.

### 핵심 구현 내용
* **YOLO + OpenCLIP 하이브리드 공간 판별 (`estimate_place_hybrid`)**
  * **1차 판별 (YOLOv8m):** 이미지 내 주요 객체를 탐지하고 클래스별 가중치 합산 점수(`YOLO_PLACE_THRESHOLD`) 및 1·2위 점수 격차(`margin`)를 계산해 공간을 추론합니다.
  * **2차 교차 검증 (OpenCLIP `ViT-B-32`):** 객체만으로 구분이 모호하거나 새로운 공간(강의실, 전시장, 지하철역, 약국 등 24개 클래스)인 경우 CLIP 이미지-텍스트 코사인 유사도(`logit_scale` 적용 Softmax)를 결합하여 최종 장소를 확정합니다.
* **다중 이미지 다수결 추론 (`/analyze-multiple`)**
  * 최대 4장의 연속 이미지를 분석한 뒤 다수결 투표(동표 시 신뢰도 합산 우선)를 통해 단일 프레임의 오인식을 방지합니다.
* **추론 최적화 및 스레드 안전성**
  * 서버 시작(`lifespan`) 시 텍스트 임베딩(`clip_text_features`)을 사전 계산하여 캐싱함으로써 요청당 연산량을 최소화했습니다.
  * `threading.Lock`과 FastAPI `run_in_threadpool`을 적용하여 비동기 이벤트 루프 블로킹 및 동시 요청 시 GPU 메모리 충돌을 방지했습니다.

### API 명세
| Method | Endpoint | 설명 |
| :--- | :--- | :--- |
| `GET` | `/` | 서버 상태 및 GPU(CUDA) 가용 여부 확인 |
| `POST` | `/analyze` | 단일 이미지 업로드 후 공간(`place`), 신뢰도(`confidence`), 탐지 객체(`objects`) 반환 |
| `POST` | `/analyze-multiple` | 최대 4장의 이미지를 종합 분석하여 다수결 기반 최종 공간 및 히스토리 반환 |

---

## 2. Feedback Server ([`feedback_server` 브랜치](https://github.com/2kim2/2026_Capstone_project/tree/feedback_server))

경량 로컬 LLM(`Qwen2.5-3B`, 4-bit 양자화)을 활용하여 학습자의 회화 데이터를 분석하고, 대화 중 실시간 번역 및 대화 종료 후 종합 학습 리포트를 생성합니다.

### 핵심 구현 내용
* **4단계 배치 파이프라인 (`run_pipeline`) 및 자동 품질 검증·재시도**
  * **1단계 (일괄 배치 생성):** 대화 요약(Summary), 턴별 구어체 번역(Translation), 학습자 발화 교정(Paraphrase), 핵심 어휘 뜻 추출(Meaning)을 프롬프트 길이순으로 정렬하여 동적 배치(`BATCH_SIZE`)로 한 번에 추론합니다.
  * **2단계 (규칙 기반 검증 및 자가 수정 재시도):** 번역 누락, 원문에 없는 수량 추가, 외국어 혼입, 부적절한 높임말("당신", 화자 자기 높임 등)을 정규표현식으로 자동 탐지(`translation_problems`, `paraphrase_problem`)하고 실패한 항목만 선별 재시도합니다.
  * **3~4단계 (Diff 기반 문법 설명):** `difflib.SequenceMatcher`로 원문과 교정문의 실제 변경 구간(`word_diff`)만 추출해 한국어 설명을 생성하며, 영어 혼입 시 자동 재시도합니다.
* **토큰 레벨 외국 문자 차단 (`LogitsProcessor`)**
  * 모델 생성 단계에서 한글·영어·기본 문장부호 외의 문자(한자, 일본어 등) 토큰 확률을 `-inf`로 마스킹하여 환각 출력을 원천 차단했습니다.
* **하이브리드 어휘 추출 및 실시간 캐싱**
  * `spaCy` 품사/의존구문 분석과 `wordfreq`(Zipf 빈도)를 결합해 학습 가치가 높은 복합명사·구동사·단어를 선별하고, 도메인 용어집(`GLOSSARY`) 및 LRU 캐시(`TRANSLATION_CACHE`, `MEANING_CACHE`)를 통해 응답 속도를 극대화했습니다.

### API 명세
| Method | Endpoint | 설명 |
| :--- | :--- | :--- |
| `POST` | `/translate` | 회화 진행 중 단일 발화를 실시간 번역하고 결과를 LRU 캐시에 저장 |
| `POST` | `/feedback` | 전체 대화 내역(`conversation`)을 분석하여 요약, 턴별 번역, 학습자 발화 교정·설명, 전체 단어장 반환 |

---

## 설치 및 실행 방법

각 서버는 해당 브랜치를 클론하여 독립적으로 실행합니다.

### 1. Vision Server 실행 (8000번 포트)
```bash
git clone -b vision_server --single-branch [https://github.com/2kim2/2026_Capstone_project.git](https://github.com/2kim2/2026_Capstone_project.git) vision_server
cd vision_server

pip install fastapi uvicorn torch torchvision ultralytics open-clip-torch pillow opencv-python numpy
uvicorn main:app --host 0.0.0.0 --port 8000
