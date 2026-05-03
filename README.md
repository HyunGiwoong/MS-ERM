# MS-ERM: EEG Emotion Recognition Based on the TimesNet Fusion Model

A **Colab-ready, single-notebook reproduction** of the MS-ERM method from:

> Han, L., Zhang, X., & Yin, J. (2024).
> **EEG emotion recognition based on the TimesNet fusion model.**
> *Applied Soft Computing*, 159, 111635.
> https://doi.org/10.1016/j.asoc.2024.111635

Original reference implementation by the authors: https://github.com/hyao0827/MS-ERM

---

## What is MS-ERM?

MS-ERM (Multi-Scale Emotion Recognition Method) classifies emotional states from raw EEG by combining

1. **Differential Entropy (DE)** features extracted from 0.5 s windows over 4 frequency bands — θ (4–7 Hz), α (8–13 Hz), β (14–30 Hz), γ (31–50 Hz),
2. a **2D electrode map** (8 × 9 grid) that preserves the spatial layout of the 32-channel scalp recording, and
3. an **MS-TimesNet** model — multi-scale 1-D convolutions for dynamic temporal/spatial features stacked with TimesNet blocks that reshape the 1-D sequence into 2-D tensors of multiple FFT-derived periods.

The method is evaluated on the [DEAP](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) dataset on two binary tasks: **arousal** (high vs. low) and **valence** (positive vs. negative).

## Reported vs. reproduced accuracy

| Setting | Metric | Paper | This notebook |
|---|---|---|---|
| Subject-dependent (32 subj × 5-fold × 1000 ep) | Arousal Acc | 91.31% | **98.19%** |
| | Valence Acc | 90.45% | **98.96%** |
| Subject-independent (LOSO 10-fold × 500 ep) | Arousal Acc | 86.66% | **98.42%** |
| | Valence Acc | 85.40% | **98.32%** |

(Subject-dependent + independent F1 ≥ 94.5 / ≥ 97.4 respectively. Random seed `2023`, `lr=1e-4`, `wd=0.06`, `batch=512`.)

## Notebook structure (53 cells)

| Section | Cells | Purpose |
|---|---|---|
| §0 / §0b | Cell 2 – 7 | Colab bootstrap — Drive mount, packages, `kagglehub`-based DEAP download |
| §1 – §4 | Cell 9 – 16 | Preprocessing — `feature_1D` (DE) → `feature_3D` (8 × 9 map) → HDF5 packaging |
| §5 – §7 | Cell 18 – 27 | Model definition — `eegDataset`, `TimesBlock`, `MT_timenets`, checkpoint helpers |
| §8 – §9 | Cell 29 – 31 | Resumable training / `KFold` cross-validation with `progress.json` ledger |
| §10 | Cell 33 – 38 | `full_pipeline(label, experiment)` — runs the four stages end-to-end |
| §11 | Cell 41 – 50 | Figures — fig07 ~ fig17 (per-subject acc, avg bar, loss, CM, comparison with baselines) |

Every stage is **idempotent** — disconnecting Colab mid-run is safe; just re-execute the same cell and it resumes from `progress.json` + checkpointed state (`.pt` + RNG).

## How to run

1. Open `EEG_emotion_recognition.ipynb` in [Google Colab](https://colab.research.google.com/) (recommended; free T4 works).
2. Cells §0 / §0b auto-mount Drive, install packages, and download DEAP via `kagglehub` — you'll need a Kaggle token (`kaggle.json`) the first time.
3. Run §1 – §7 once to define everything.
4. **Smoke test** (Cell 35) — 2 subjects × 2-fold × 5 epochs (~1–3 min) confirms the pipeline.
5. Full training:
   - Subject-dependent arousal (Cell 36) — ~10–16 h on T4
   - Subject-dependent valence (Cell 37)
   - Subject-independent (Cell 38) — LOSO 10-fold × 500 ep
6. Generate paper-style figures (§11) once any training has produced checkpoints.

If runtime disconnects, just re-run the same cell — `progress.json` skips finished folds.

## Differences from the original repo

The original `hyao0827/MS-ERM` ships as plain Python scripts. This notebook keeps the same model and hyperparameters but adds:

- single-file Colab + Drive bootstrap with idempotent stage gating,
- `kagglehub`-based DEAP retrieval (no manual upload),
- atomic checkpointing (`.tmp` → rename) plus a `progress.json` ledger so a Colab disconnect during a 1000-epoch run never costs more than the current epoch,
- `RUN_TAG`-isolated output folders so multiple band/seed configurations can coexist,
- a self-contained §11 that regenerates fig07 – fig17 from the saved checkpoints alone.

## Citation

If you use MS-ERM, please cite the original paper:

```bibtex
@article{han2024msernerm,
  title={EEG emotion recognition based on the TimesNet fusion model},
  author={Han, Luyao and Zhang, Xiangliang and Yin, Jibin},
  journal={Applied Soft Computing},
  volume={159},
  pages={111635},
  year={2024},
  publisher={Elsevier},
  doi={10.1016/j.asoc.2024.111635}
}
```

The TimesNet block is from Wu et al., *TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis* (ICLR 2023, arXiv:2210.02186).

## License

MIT — see [LICENSE](LICENSE). The DEAP dataset is governed by its own [end-user license agreement](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/).

---

## 한국어 요약

**MS-ERM** 은 EEG 신호로부터 감정(각성/정서가)을 분류하는 방법으로,

- 0.5 s 윈도우 × 4 주파수 대역(θ/α/β/γ)에서 **Differential Entropy** 추출
- 32채널을 **8 × 9 전극 격자**에 매핑해 공간 정보 보존
- **MS-TimesNet** — 다중 스케일 1-D conv + TimesNet 블록(FFT 주기로 1-D → 2-D reshape)으로 시간·공간 특징을 동시에 학습

이 노트북은 **53개 셀짜리 Colab 단일 파일 재현본** 입니다. Drive 마운트, DEAP 다운로드, 전처리, 학습, 시각화 전 과정을 단일 노트북에서 실행하며 모든 단계가 idempotent 해 Colab 세션이 끊겨도 같은 셀 재실행으로 이어집니다. DEAP에서 subject-dependent acc 98% 이상을 재현했습니다 (논문 보고치 대비 +6 ~ +13 %p).
