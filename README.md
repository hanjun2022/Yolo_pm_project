# 지하철 PM 반입 감지 시스템 (Raspberry Pi 5 + DEEPX DX-M1)

광폭 개찰구 앞 카메라 영상에서 개인형 이동장치(PM)를 찾아, 지하철 반입 규정에 따라
**위험 / 확인 필요 / 조건부 허용 / 정상**으로 판정하고 화면에 실시간으로 표시한다.

- 1차 탐지: YOLO11n (9클래스) → ONNX → DX-Compiler(INT8) → `pm9.dxnn`, NPU에서 실행
- 2차 분류: YOLO11n-cls (일반 / 전기자전거) → `ebike_cls.onnx`, CPU(onnxruntime)에서 실행
- 실행: DEEPX `dx_app`의 비동기(Async) 파이프라인 + 판정 규칙 (`pm9_async.py`)

## 1. 폴더 구성

| 파일 | 설명 |
|---|---|
| `pm9_async.py` | 실행 프로그램. 탐지 → 2차 분류 → 판정 → 화면 표시 (FPS 포함) |
| `pm9.dxnn` | 1차 탐지 모델 (NPU용, INT8) |
| `pm9.onnx` | 1차 탐지 모델 원본 (FP32). 정확도 비교용 |
| `ebike_cls.onnx` | 2차 전기자전거 분류 모델 (CPU용) |
| `config.json` | 후처리 기준값, 자전거 허용 규칙(요일·공휴일·시간대) |
| `pm9.json` | DX-Compiler 변환 설정 (입력 크기, 전처리, 양자화 보정) |
| `eval_map.py` | 양자화 정확도 비교 (ONNX FP32 vs DXNN INT8 mAP) |

## 2. 클래스와 판정 규칙

| 클래스 | 판정 | 화면 |
|---|---|---|
| kickboard, balance_board | 위험 | 빨강 실선 |
| skateboard (일반·전동 구분 불가) | 확인 필요 | 빨강 점선 |
| bicycle — 허용 시간이 아닐 때 (평일) | 위험 | 빨강 실선 |
| bicycle — 허용 시간 (주말·공휴일) + 2차 분류 결과 | 일반: 조건부 허용 / 전기: 위험 / 애매: 확인 필요 | 초록 / 빨강 / 빨강 점선 |
| wheelchair, person, stroller, suitcase, folding_cart | 정상 | 회색 |

- 자전거 규칙 기준: 서울교통공사 1~8호선 (평일 반입 불가, 주말·공휴일 일반 자전거 허용, 전기자전거 상시 불가)
- 공휴일: `holidays` 패키지의 한국 공휴일(설·추석·대체공휴일 포함) + `config.json`의 `extra_holidays`
- 노선별 예외(예: 7호선 평일 10~16시)는 `config.json`의 `allow_weekday_hours`로 설정 (향후 확장)

## 3. 실행 환경 준비 (라즈베리파이)

DEEPX 런타임(`dx-all-suite`)이 설치되어 있다고 가정한다.

```bash
source ~/dx-all-suite/dx-runtime/venv-dx-runtime/bin/activate
pip install onnxruntime holidays          # 2차 분류기, 공휴일 판단
sudo timedatectl set-timezone Asia/Seoul  # 요일·시간 판단 기준
dxrt-cli -s                               # NPU(DX-M1) 인식 확인
```

`dx_app` 위치가 기본값(`~/dx-all-suite/dx-runtime/dx_app/src/python_example`)과 다르면:

```bash
export DX_APP_PY=<dx_app 경로>/src/python_example
```

## 4. 실행

```bash
cd ~/pm9_npu
python3 pm9_async.py --model pm9.dxnn --video 영상.mp4          # 오늘 날짜로 판정
python3 pm9_async.py --model pm9.dxnn --camera 0                # USB 카메라
python3 pm9_async.py --model pm9.dxnn --rtsp rtsp://주소        # 네트워크 카메라(CCTV)
python3 pm9_async.py --model pm9.dxnn --video 영상.mp4 --day weekend   # 시연용 강제 지정 (weekday / weekend / holiday)
python3 pm9_async.py --model pm9.dxnn --video 영상.mp4 --no-display     # 화면 없이 속도만 측정
```

- 화면 왼쪽 위: 장면 전체의 최종 판정, 오른쪽 위: 실시간 FPS
- 노트북에서 원격 시연: TigerVNC로 파이 화면에 접속해 실행 (`vncviewer <파이 주소>`)
- SSH로 원격 실행하면서 파이 화면에 창을 띄울 때는 `DISPLAY=:0 QT_QPA_PLATFORM=xcb`를 지정하고 `WAYLAND_DISPLAY`는 비운다

## 5. 모델 변환 (학습 PC)

### 5-1. 학습 (Ultralytics, 전이학습)
COCO 사전학습 YOLO11n에서 시작해 PM 데이터셋으로 파인튜닝한다.
```bash
yolo detect train model=yolo11n.pt data=data.yaml epochs=60 imgsz=640 batch=16 patience=20
yolo classify train model=yolo11n-cls.pt data=<전기자전거 분류 폴더> epochs=60 imgsz=224
```

### 5-2. ONNX 내보내기
```bash
yolo export model=best.pt format=onnx imgsz=640 opset=12 simplify=True dynamic=False
yolo export model=<분류기 best.pt> format=onnx imgsz=224 opset=12 simplify=True
```

### 5-3. DX-Compiler로 INT8 컴파일
```bash
dxcom -m pm9.onnx -c pm9.json -o output --gen_log
```
`pm9.json` 설정:

| 항목 | 값 | 의미 |
|---|---|---|
| `inputs.images` | `[1, 3, 640, 640]` | ONNX 입력 이름·크기와 같아야 함 |
| `default_loader.dataset_path` | `calibration_images` | 양자화 보정용 사진 폴더 (검증 데이터에서 무작위 100장) |
| `preprocessings` | resize 640 → BGR2RGB → ÷255 → HWC→CHW | 학습 때와 같은 전처리 |
| `calibration_num` | `100` | 보정에 쓰는 사진 수 |
| `calibration_method` | `ema` | 활성값 범위를 지수이동평균으로 추정 (이상치에 덜 민감) |

결과: `output/pm9.dxnn` (FP32 → INT8, 약 3.7MB)

## 6. 양자화 정확도 확인

같은 검증 사진을 FP32(ONNX)와 INT8(DXNN)로 돌려 mAP를 비교한다.
전처리·후처리는 dx_app 것을 그대로 쓰고 엔진만 바꾸므로, 차이는 양자화와 NPU 컴파일 때문이다.

```bash
python3 eval_map.py --backend onnx --model pm9.onnx --data val_eval   # FP32
python3 eval_map.py --backend dxnn --model pm9.dxnn --data val_eval   # INT8 (파이에서)
```
`val_eval/` 구조: `images/*.jpg`, `labels/*.txt` (YOLO 형식). 결과는 `*_map.json`으로 저장된다.

## 7. 처리 구조 (Async)

```
읽기 → 전처리(Letterbox 640) → NPU 추론(run_async) → 대기 → 후처리(NMS) → 2차 분류·판정·그리기 → 화면
```
단계별로 스레드를 나눠 NPU가 한 프레임을 계산하는 동안 CPU가 다른 프레임의 전·후처리를 한다.
동기(Sync) 방식보다 처리량이 높다 (`--no-display`로 두 방식 비교 가능).

## 8. 알려진 한계

- 접은 자전거(상시 허용)와 펼친 자전거를 구분하지 않는다
- 전동·일반 스케이트보드를 구분하지 않아 항상 "확인 필요"로 표시한다
- 판정은 프레임 단위이며, 프레임 투표(N 중 M)와 알림 전송은 아직 넣지 않았다
- 2.5m 높이 CCTV 각도의 정확도는 직접 촬영 영상으로 확인이 필요하다
