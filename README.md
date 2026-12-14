# Vision Server — AI 기반 공간 및 객체 인식 서버

> **소속 프로젝트:** [2026 Capstone Project (2kim2/2026_Capstone_project)](https://github.com/2kim2/2026_Capstone_project_LIVENG)  
> **브랜치:** `vision_server` (Port: `8000`)

객체 탐지 모델(**YOLOv8m**)과 시각-언어 임베딩 모델(**OpenCLIP ViT-B-32**)을 결합한 2단계 하이브리드 파이프라인을 통해, 사용자가 촬영한 이미지로부터 **현재 공간(장소)과 주변 객체를 실시간으로 인식**하여 상황별 영어 회화 시나리오를 매칭하는 FastAPI 백엔드 서버입니다.

---

## 1. 파일 구조 (Directory Structure)

```text
vision_server/
├── main.py                  # FastAPI 엔드포인트 (/analyze, /analyze-multiple) 및 하이브리드 공간 판별 로직
├── place_estimator.py       # YOLOv8m 객체 탐지 결과 기반 가중치 공간 추론 모듈
├── weights.py               # 14개 주요 공간별 COCO 객체 가중치 매핑 테이블 (PLACE_WEIGHTS)
├── clip_estimator.py        # OpenCLIP (ViT-B-32) 기반 제로샷(Zero-shot) 24개 공간 분류 모듈
└── .gitignore               # 모델 가중치(*.pt, models/) 및 캐시 파일 제외 설정
```

---

## 2. 기술 스택 (Tech Stack)

| 구분 | 기술 및 라이브러리 | 적용 목적 |
| :--- | :--- | :--- |
| **Web / API** | `FastAPI`, `Uvicorn`, `Pydantic` | 비동기 REST API 서버 구축 및 멀티파트 이미지 업로드 처리 |
| **Object Detection** | `Ultralytics (YOLOv8m)`, `PyTorch` | 이미지 내 사물 탐지 및 객체 가중치 기반 1차 공간 추론 |
| **Vision-Language** | `OpenCLIP (ViT-B-32)` | 이미지-텍스트 코사인 유사도 기반 제로샷 공간 분류 및 교차 검증 |
| **Image Processing** | `OpenCV`, `Pillow (PIL)`, `NumPy` | EXIF 회전 메타데이터 보정, 이미지 디코딩 및 텐서 전처리 |

---

## 3. 핵심 아키텍처 및 파이프라인

### ① YOLO + OpenCLIP 2단계 하이브리드 공간 판별 (`estimate_place_hybrid`)
단일 객체 탐지 모델의 한계(객체가 적은 공간 인식 불가)와 제로샷 분류 모델의 한계(세부 사물 구성 무시)를 상호 보완하기 위해 2단계 판별 로직을 설계했습니다.

1. **1차 판별 — 객체 가중치 기반 공간 추론 (`place_estimator.py` & `weights.py`)**
   * `YOLOv8m`으로 이미지 내 객체를 탐지한 뒤, `PLACE_WEIGHTS`에 정의된 **14개 핵심 공간**(`cafe`, `restaurant`, `office`, `classroom`, `park`, `street`, `kitchen`, `living_room`, `bedroom`, `bathroom`, `beach`, `airport`, `zoo`, `library`)별로 탐지 객체의 가중치를 합산합니다.
   * **변별력 극대화 설계 (`weights.py`):** 여러 공간에 공통으로 등장해 오분류를 유발하는 범용 객체(`chair` 등) 가중치는 비활성화하고, 공간을 결정짓는 고유 앵커 객체(`bed: 5`, `toilet: 5`, `couch: 5`, `airplane: 5`, `surfboard: 5` 등)에 높은 가중치(4~5점)를 부여했습니다.
   * 합산 점수가 임계값(`YOLO_PLACE_THRESHOLD`)을 넘고 1·2위 점수 격차(`margin`)가 충분하면 YOLO 판별 결과를 우선 확정합니다.
2. **2차 교차 검증 — OpenCLIP 제로샷 공간 분류 (`clip_estimator.py`)**
   * 탐지된 객체가 부족하거나 1·2위 점수 차이가 모호한 경우, 혹은 14개 외의 확장 공간(지하철역, 전시장, 약국 등 **총 24개 공간 클래스**)인 경우 `OpenCLIP (ViT-B-32)`의 이미지 임베딩과 사전 계산된 텍스트 임베딩(`clip_text_features`) 간 코사인 유사도(`logit_scale` 적용 Softmax)를 결합하여 최종 공간을 도출합니다.

### ② 다중 이미지 다수결 투표 추론 (`/analyze-multiple`)
* 단일 프레임 촬영 시 발생할 수 있는 각도 편향이나 일시적 오인식을 방지하기 위해, **최대 4장의 연속 이미지**를 입력받아 프레임별 추론을 수행한 뒤 **다수결 투표(동표 시 신뢰도 합산 우선)**로 최종 장소를 확정합니다.

---

## 4. API 명세

### ① `GET /` (서버 및 GPU 상태 확인)
* **Response Body**
```json
{
  "status": "ok",
  "cuda_available": true
}
```

### ② `POST /analyze` (단일 이미지 공간·객체 분석)
* **Request:** `multipart/form-data` (`file`: 이미지 파일)
* **Response Body**
```json
{
  "place": "cafe",
  "confidence": 0.91,
  "objects": [
    { "label": "cup", "confidence": 0.88 },
    { "label": "dining table", "confidence": 0.79 }
  ]
}
```

### ③ `POST /analyze-multiple` (다중 이미지 종합 공간 분석)
* **Request:** `multipart/form-data` (`files`: 최대 4장의 이미지 파일 리스트)
* **Response Body**
```json
{
  "place": "cafe",
  "confidence": 0.89,
  "objects": ["cup", "dining table", "cake"],
  "history": [
    { "place": "cafe", "confidence": 0.91 },
    { "place": "cafe", "confidence": 0.87 }
  ]
}
```

---

## 5. 성능 최적화 및 트러블슈팅

* **텍스트 임베딩 사전 캐싱 (`lifespan`):** 매 요청마다 24개 공간 프롬프트를 인코딩하지 않고, 서버 기동 시 `clip_text_features`를 한 번만 계산해 GPU 메모리에 캐싱함으로써 추론 속도를 크게 단축했습니다.
* **EXIF 회전 메타데이터 보정:** 스마트폰으로 세로 촬영한 이미지가 회전된 상태로 모델에 입력되어 인식률이 저하되는 문제를 해결하기 위해 `ImageOps.exif_transpose` 전처리를 적용했습니다.
* **비동기 스레드 안전성 보장:** FastAPI의 비동기 이벤트 루프 블로킹을 막기 위해 추론 함수를 `run_in_threadpool`로 실행하고, 동시 요청 시 GPU 메모리 경합을 방지하기 위해 `threading.Lock`을 적용했습니다.
