# AI — 축제 장애인전용주차구역 위반 탐지

팀 빅브레인의 AI 파트예요. 주차칸 영상에서 **차량 → 번호판 → 등록 여부 확인 → 경고음** 순서로 위반을 찾아요.
2026-12-17 멘토링 요청으로 **적재물(박스·삼각콘)로 칸을 막는 경우**도 함께 찾아요.

작업은 Google Colab Pro에서 했고, 데이터·모델은 Google Drive `bigbrain_work/` 폴더에 있어요.
이 레포에는 노트북 코드와 **실행 결과(출력)** 를 올렸어요. 지아이랩이 공개해도 되는 자료로 골라 준 데이터예요.

## 흐름

```
CCTV 영상 ─▶ 차량 탐지(YOLO26s, ByteTrack) ─▶ 주차칸 안에 3초 머묾?
                                              │
                          ┌───────────────────┴───────────────────┐
                          ▼                                       ▼
            번호판 OCR(PP-OCRv5 미세조정)              차 없이 적재물(박스·콘) 3초
            여러 장 투표로 번호 확정                              │
                          │                                       ▼
            등록 명단(registered.csv)에 없음 ─▶ 무표지주차     주차방해
            확정 못 함 ─▶ 검토 필요(경고 X)
                          │
                          ▼
              경고음 + events.csv / SQL ─▶ DB violation 테이블
```

위반 종류 이름은 DB `violation.violation_type`(무표지주차·표지부당사용·주차방해)와 같아요.

## 노트북 순서

| 노트북 | 하는 일 | 런타임 |
|---|---|---|
| `01_데이터_준비` | 지아이랩 번호판 데이터 구조 확인, OCR 학습용 데이터셋 만들기 | CPU |
| `02_번호판OCR_학습` | korean_PP-OCRv5_mobile_rec 미세조정 (정확도 43.6% → 96.6%) | GPU (Paddle) |
| `03_차량탐지_확인` | YOLO26 크기·해상도 비교 → YOLO26s @1280 선택 | GPU |
| `05_04A_적재물학습_탐지` | 적재물 모델 학습(박스·콘) + 테스트 영상 차량·적재물 탐지, 번호판 크롭 저장. 학습된 모델이 있으면 학습은 자동으로 건너뜀 | GPU (PyTorch) |
| `04C_정답검수` | 크롭 사진 보면서 번호 정답 입력하는 검수 화면 | CPU |
| `04B_전체연결_판단평가` | OCR → 투표 확정 → 위반 판단 → 평가 → events.csv/SQL → 경고음 시연 영상 | GPU (Paddle) |
| `06_DB연동_내보내기` | DB용 결과(`events_db.csv`: 종료 시각·신뢰도·카메라·증거 경로) + 증거 사진·영상 묶음(`media_ai.zip`) | CPU |

PyTorch와 Paddle이 한 런타임에서 충돌해서 **05_04A(YOLO)와 04B(Paddle)는 런타임을 따로** 써요.
실행 순서: `05_04A` → (`04C` 검수) → `04B` → `06`.

## 결과 (2026-12-17)

| 항목 | 결과 |
|---|---|
| 번호판 OCR (검증셋) | 96.6% (기본 모델 43.6%) |
| 적재물 탐지 (val) | box mAP50 0.988, cone mAP50 0.934, 테스트 영상 오탐 0 |
| 전체 연결 (테스트 영상 32대, 판독 가능 19대) | 사진 1장 정확도 83.3%, 확정률 84.2%, 확정된 번호 정답률 100%, 잘못 확정 0 |
| 속도 | 탐지 22.5 ms/프레임 (L4), OCR 41 ms/장 (T4) |

한계: 테스트 영상의 번호가 직원 차 2종뿐이라 표본이 작아요. 타이어는 라벨 데이터가 없어 빠졌어요.

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| `notebooks/` | Colab 노트북 (실행 결과 포함) |
| `models/obstacle/obstacle_best.pt` | 적재물(박스·콘) 탐지 모델, YOLO26s 미세조정 |
| `models/ocr/rec_korean_v5_ft_infer/` | 번호판 OCR 모델 (PaddleOCR 추론용: inference.json·yml·pdiparams) |
| `configs/registered.csv` | 장애인 차량 등록 명단 (`차량번호`, `비고`). 비어 있으면 확정된 차는 모두 무표지주차 |
| `results/events_raw.csv` | 04B 판단 결과 (테스트 영상 포함 11건) — DB가 읽는 파일 |
| `results/events.csv` | 시연 영상만 뽑은 결과 (지금은 비어 있음) |
| `results/demo_video/` | 경고음 시연 영상 |

차량 탐지 모델(`yolo26s.pt`)은 Ultralytics가 실행할 때 자동으로 내려받아요.
노트북은 드라이브 `bigbrain_work/` 경로를 기준으로 돌아가요. 레포의 `models/`·`configs/`를 같은 이름으로 드라이브에 두면 돼요.

## DB 연동

`06_DB연동_내보내기`가 만든 `events_db.csv`(예전에는 `results/events_raw.csv`)를 DB 레포의 `scripts/load_ai_events.py`가 읽어서 `violation` 테이블에 넣어요.
증거 사진·영상(`media_ai.zip`)은 서버 `/opt/parking-media/`에 풀고, DB `image_path`·`video_path`에는 그 아래 경로(`ai/20261224/…jpg`)가 들어가요.
서버에 넣는 명령은 06 노트북 5번에 있어요.
칸 번호 → 주차장 대응은 DB 레포 `data/manual/camera_zone_map.csv`에 있어요. 자세한 건 DB 레포 `docs/AI_EVENTS.md`.

## 설정 파일 (드라이브 `bigbrain_work/configs/`)

- `zones.json`: 영상별 주차칸 다각형 (0~1 비율 좌표). 없으면 화면 전체를 한 칸으로 봐요.
- `registered.csv`: 장애인 차량 등록 명단 (`차량번호` 열).

## 올리지 않는 것

용량이 커서 드라이브에만 둬요 (`.gitignore`에 막아 둠).

- 학습 데이터셋(지아이랩 번호판·박스·콘 이미지), 원본 CCTV 영상
- 번호판 크롭 사진 폴더, 학습 중간 결과(`runs/`)
