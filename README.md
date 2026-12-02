# HRI Continuous Training — S5 on forearm EMG (s5-femg)

Decode 22 hand and wrist joints continuously from forearm EMG with a causal S5 state-space model, pooled over eleven
public EMG datasets that are put on one **virtual electrode band** first. The model is pretrained self-supervised on
every dataset's EMG, then trained on the datasets with hand kinematics.

The repo holds **one model and one approach per branch**. This branch ports the thesis pipeline (data, calibration,
kinematic correction, S5 model, pretraining, training) as it is.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"     # ".[dev,viz]" to render docs/diagrams
pre-commit install
dvc pull data/pooled_200hz.dvc   # the built dataset (~22 GB): all that training needs
```

S3 access for DVC is described in [docs/dvc-access.md](docs/dvc-access.md). `dvc pull` without a target also fetches
the interim sessions (~25 GB) and the calibration (`data/calibration_200hz`), only needed to rebuild.

## Pipeline

Diagrams of every stage are in [docs/diagrams](docs/diagrams) (`make -C docs/diagrams` renders them).

```
scripts/pull_data.py            data/raw/<dataset>                  download (resumable, S3 sync for PhysioNet)
scripts/build_dataset.py        -> data/interim_200hz/              EMG 200 Hz, causal high-pass + notch, joints (rad) 100 Hz
scripts/calibration_baseline.py -> data/calibration_200hz/          baseline.npy, placements.parquet: where every band sits
scripts/kinematic_baseline.py   -> data/calibration_200hz/          kinematics.json: each dataset's glove correction
scripts/build_dataset.py        -> data/pooled_200hz/               virtual band (8 electrodes), labels 0-1, the two indexes
scripts/pretrain.py             -> runs/pretrain/model.pt           front-end + S5 blocks, masked envelope prediction
scripts/train.py                -> runs/pooled/ (or runs/<subject>) joint regression, test per subject
```

`scripts/build_dataset.py` runs twice: the first run builds the interim sessions and stops for the two baselines (they
are fitted on the interim sessions), the second builds the pooled dataset. Every stage resumes and skips what is
already built with the same settings.

Run the scripts from the repo root (`python scripts/train.py` after `pip install -e .`, or `python -m scripts.train`).
Every setting is in [params.yaml](params.yaml): `data:` (datasets, split, sampling), `processor:` (filters, rates,
label scale), `pretrain:`, `train:` and `model:`.

## Data

| dataset | subjects | device (group) | labels |
|---|---|---|---|
| emg_fk | 20 intact | MindRove 8-ch dry band (mindrove) | MediaPipe angles |
| ninapro_db2 | 40 intact | 12 Delsys Trigno (delsys_trigno) | CyberGlove II |
| ninapro_db3 | 10 amputees | 12 Delsys Trigno | cues only |
| ninapro_db4 | 10 intact | 12 Cometa (cometa) | cues only |
| ninapro_db5 | 10 intact | 2 Myo armbands (myo) | CyberGlove II |
| ninapro_db7 | 20 intact + 2 amputees | 12 Delsys Trigno IM | CyberGlove II |
| ninapro_db8 | 10 intact + 2 amputees | 16 Delsys Trigno IM, 2 rings | calibrated glove (other hand) |
| great | 8 intact | 16 Delsys Trigno, 2 rings | pretraining only |
| grabmyo | 43 intact, 3 days | OT EMG-USB2+, 4 rings (ot_monopolar) | cues only |
| emg_epn612 | 612 users | Myo (myo) | cues only |
| putemg | 44 intact | OT MEBA, 3 rings (ot_monopolar) | cues only |
| capgmyo_dba | 18 intact | 128-electrode HD grid (hd_grid) | cues only |

Each dataset is described in `src/data/datasets/config/<name>.yaml` (electrode layout, rates, cue mapping onto the
shared gesture vocabulary `src/data/config/gestures.yaml`, notes).

- **Interim** (`src/process/processor.py` `process`): EMG resampled to 200 Hz, causal 3 Hz high-pass and mains notch,
  joints on the canonical 22-joint skeleton (`src/data/joints.py`) at 100 Hz, aligned to the EMG, the first 0.2 s
  of every segment unlabelled; per channel the EMG anchors (floor and active level of the moving RMS).
- **Calibration baseline** (`src/process/calibration.py`): for every session the covariance of its EMG during the
  calibration movements (rest, fist, hand open, wrist flexion/extension, deviations, ...). Any placement of the band
  (ring height, rotation, mirror) then gives the power pattern around the forearm exactly. The baseline: the mean
  pattern per movement over the intact train sessions once aligned (every dataset alike), inconsistent sessions
  trimmed, the frame turned so that wrist flexors sit palmar (0°) and radial deviation radial (+90°). Every session
  is then placed: its own best rotation when confident, else its dataset's.
- **Kinematic correction** (`src/process/kinematics.py`): labels on one anatomical scale (0 open / 1 closed per joint,
  `src/process/config/kinematics.yaml`), each dataset's glove corrected (gain and offset per joint) so that the
  postures it shares with the reference datasets (NinaPro DB2, DB5) land where theirs do; implausible joints dropped.
- **Pooled** (`prepare`): the EMG on the virtual band (`src/process/virtual_array.py`: 8 electrodes every 45° at
  the band's calibrated height, a Gaussian-weighted mean of the real channels, common average off monopolar
  channels), each channel / its active level; joints 0-1. Two indexes: `pretrain.parquet` (every train session, drawn
  by active seconds) and `regression.parquet` (sessions with kinematics, train and test), with p = how often a
  session is drawn: setup and dataset by seconds^0.5, subjects of a dataset alike (`src/process/sampling.py`).

Split: 20 % of each dataset's subjects (per condition) are test, drawn once; `ninapro_db8/s11` (an amputee) is always
test. Validation: 10 % of the intact train subjects of each dataset.

## Model

`src/network/model.py`: EMG (B, 8, 2L) at 200 Hz → joints (B, L, 22) at 100 Hz, causal (frame k only uses EMG up to
its end), ~139 k parameters.

```
SpatialConv   causal Conv1d 8 -> 128 (3 taps) -> |x| -> mean over the last 50 ms, every 10 ms -> log1p
S5Block x 2   x + Dropout(GLU(Linear(Dropout(GELU(S5(LayerNorm(x)))))))
              S5: one diagonal complex SSM of 64 modes shared by the 128 features, HiPPO-N init in 4 blocks, ZOH,
              learned dt per mode (5-100 ms); trained as an FFT convolution, streamed with `S5.step`
head          LayerNorm + Linear 128 -> 22
```

- **Pretraining** (`src/training/pretrainer.py`): from a corrupted window (up to 2 channels and 2 time spans zeroed,
  gain, noise, band rotation), predict the clean envelope of every channel now and 50, 100 and 200 ms ahead. The
  front-end and S5 blocks are kept, the pretraining head thrown away.
- **Training** (`src/training/trainer.py`): random 8 s windows drawn by the index p, the first 0.5 s left out of the
  loss (S5 warm-up), masked MSE over the labelled joints; augmentation (gain ±20 %, rotation ±½ electrode, noise);
  AdamW with three groups (S5 dt/A/B: lower lr, no decay; spatial front-end; the rest), OneCycle or
  warmup-stable-decay. Best epoch by validation finger-flexion Pearson r; test on whole recordings as they stream.
- **Probes** (`src/network/probing.py`, [layertrace](https://github.com/MarcosOriolPago/layertrace)): effective rank,
  drift, linear probes and PCA of every layer, each epoch, into the run folder.

## Outputs

`runs/pretrain/`: `model.pt`, `log.csv`. `runs/pooled/` (or `runs/<dataset>_<subject>/` with `--subject`):
`params.yaml` (what it ran with), `model.pt` (best epoch), `log.csv` (per epoch), `test_joints.csv` (r, RMSE per
joint), `test_subjects.csv` (finger-flexion r and RMSE per test subject, pooled runs), the probes.

## GPU (SkyPilot)

```bash
sky launch -c hri-gpu sky/train.yaml --env SMOKE_TEST=1   # once: create the machine, check GPU + S3
sky exec hri-gpu sky/train.yaml                           # dvc pull the pooled data, pretrain, train
sky exec hri-gpu sky/train.yaml --env STAGES=train        # train only
sky/fetch.sh                                              # runs/ back
```

## Data versioning

Raw recordings are downloaded from their sources and not versioned. DVC versions the interim sessions, the
calibration and the pooled dataset (`data/*.dvc`, remote `s3://hri-control/dvc/pretrainregress`). After rebuilding:
`dvc add data/pooled_200hz data/calibration_200hz data/interim_200hz && dvc push`, then commit the `.dvc` files.
