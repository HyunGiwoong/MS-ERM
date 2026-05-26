# PROMPTS LOG

## 1. 과제 목표
- 타겟 논문: MMST-ViT: Climate Change-aware Crop Yield Prediction via Multi-Modal Spatial-Temporal Vision Transformer (ICCV 2023)
- 목표: AI 코딩 툴을 활용하여 오픈소스 코드 구현 및 분석 수행

## 2. 사용 도구
- Claude (Anthropic)
- Google Colab + Google Drive
- Python (torch, timm, einops, h5py, huggingface_hub, scikit-learn, scipy, tensorboard)
- GitHub: https://github.com/fudong03/MMST-ViT
- 데이터셋: Tiny CropNet (HuggingFace: fudong03/Tiny-CropNet)

## 3. 실제 사용한 프롬프트 요약
1. "MMST-ViT 논문이 사전학습 200epoch + 파인튜닝 100epoch 2단계 구조인데, 저장소의 `main_pretrain_*.py` / `main_finetune_*.py` 가 각각 이 두 단계에 대응하는지 코드와 논문을 대조해서 확인해줘."
2. "이 2단계를 Colab GPU에서 실행할 노트북을 만들려고 해. ①12시간 제한 대비 체크포인트 자동 재개 ②Drive 영구 저장 ③매 epoch 지표 기록이 필요해. 원본 코드는 수정하지 않고 그대로 사용하는 방향으로 골격을 잡아줘."
3. "Tiny CropNet 전체가 수십 GB라 전체를 받기에는 부담이 커. `build_config_soybean.py` 를 확인해보니 실제 target FIPS 는 4개 주 10개 카운티뿐이더라고. `allow_patterns` 로 해당 카운티들만 부분 다운로드하도록 해줘."
4. "다운로드 중 Colab VM `/tmp` 88GB 가 모두 소진되면서 중단돼. 받는 데이터 양에 비해 과도한데, xet 프로토콜이 `/tmp` 에 청크를 전개하는 것이 원인으로 보여. `is_xet_available()` 를 False 로 비활성화해줘."
5. "데이터 로더가 경로를 찾지 못해. 확인해보니 HF 폴더명(`USDA Crop Dataset`)이 JSON 경로 규칙(`USDA/`)과 달라서야. 다운로드 직후 폴더명을 rename 하도록 해줘."
6. "`from torch._six import inf` 에서 ModuleNotFoundError 가 발생해. `torch._six` 는 PyTorch 1.12부터 제거된 모듈이니, 원본을 수정하는 대신 가짜 `torch._six` 모듈을 `sys.modules` 에 등록하는 shim 으로 우회하자."
7. "`torch.load` 가 PyTorch 2.6부터 `weights_only=True` 가 기본값이라 체크포인트 로드가 실패해. wrap 해서 False 를 주입하되, 셀을 반복 실행해도 중첩 wrap 이 발생하지 않도록 idempotent 하게 만들어줘."
8. "argparse 가 Jupyter 커널 인자와 충돌하니 `SimpleNamespace` 로 대체해서 인라인 실행되도록 해줘. timm 은 `timm.models.layers` 경로 문제 때문에 0.5.4로 고정하고."
9. "런타임을 재시작하면 `/content` 내용이 사라지니, 학습 셀 앞부분에 저장소·JSON 이 없으면 자동으로 다시 clone/build 하는 self-heal 을 넣어줘. Drive 의 체크포인트만 남아 있으면 학습을 이어갈 수 있게."
10. "best 체크포인트 하나로 RMSE / R² / Corr / MAE 4개 지표를 한 번에 산출하는 평가 셀을 만들어줘. 학습 로그는 TensorBoard 로 확인할게."
11. "[결과 수치 전달] RMSE 는 논문에 근접한데 R²·Corr 의 차이가 큰 편이야. 카운티 10개만 사용하고 epoch 을 완주하지 못한 영향이 맞는지 원인을 정리해줘."

## 4. 실행 과정 로그 요약
- GitHub 저장소 클론 및 논문↔파일 매핑 확인 (사전학습/파인튜닝 2단계)
- Drive 마운트 → `MyDrive/mmst_vit_workspace/` 에 data·checkpoints·logs 디렉토리 구성
- 의존성 설치 (numpy<2, timm 0.5.4, einops 0.6.1, h5py 3.9.0) 후 런타임 자동 재시작
- Tiny CropNet 부분 다운로드 (4개 주 10개 카운티, hf-xet 비활성화, 폴더명 정합화)
- `config/build_config_soybean.py` 로 soybean_train/val.json 생성 (config 디렉토리 내 실행)
- 호환성 shim 등록 후 원본 코드 무수정 인라인 실행 (argparse → SimpleNamespace)
- 사전학습 → 파인튜닝 (체크포인트 자동 재개 + self-heal)
- TensorBoard 로깅 + best 모델 4지표(RMSE/R²/Corr/MAE) 산출

## 5. 오류와 해결
- `ValueError: numpy.dtype size changed` → h5py 3.9.0(NumPy 1.x 빌드)과의 ABI 충돌. `numpy<2` 로 다운그레이드 후 런타임 자동 재시작
- `ModuleNotFoundError: No module named 'torch._six'` → PyTorch 1.12+에서 제거됨. 가짜 모듈 shim 을 `sys.modules` 에 등록 (원본 무수정)
- `torch.load` weights_only 기본값 변경(PyTorch 2.6+) → `torch.load` 를 wrap 후 `weights_only=False` 주입, idempotent 처리로 중첩 wrap 방지
- `ModuleNotFoundError: timm.models.layers` → 최신 timm 의 경로 변경. `timm==0.5.4` 로 고정
- argparse `SystemExit: 2` (Jupyter 커널 인자 충돌) → `SimpleNamespace` 로 인자 직접 주입
- Colab VM `/tmp` 88GB 소진 → huggingface_hub 의 xet 청크 전개가 원인. `is_xet_available()` False 패치로 일반 다운로드 강제
- 데이터 로더 경로 불일치 → HF 폴더명을 JSON 경로 규칙(`USDA/`, `WRF-HRRR/`)으로 rename
- 런타임 재시작 시 `/content` 휘발 → 셀 앞단 self-heal(저장소·JSON 자동 재생성) 추가

## 6. 최종 산출물
- `MMST-ViT_Colab.ipynb`: 호환성 shim + 부분 다운로드 + 체크포인트 재개 포함 최종 실행 노트북
- 구현 실행 결과(부분 데이터·부분 epoch): RMSE=5.27, R²=0.59, Corr=0.77
- 논문 보고치(전체 카운티·200+100 epoch): RMSE=5.18, R²=0.79, Corr=0.89
- RMSE 는 논문 대비 근접(차이 0.09), R²·Corr 의 차이는 데이터·epoch 규모 축소에 기인
