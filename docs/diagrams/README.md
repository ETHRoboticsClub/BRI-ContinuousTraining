# Diagrams

Journal-style figures of the pipeline, drawn with [Typst](https://typst.app) and CetZ (`style.typ`: colours, cards,
heatmaps, sparklines). Render: `make -C docs/diagrams` (`pip install -e ".[viz]"`), or `typst compile <name>.typ`.

| figure | what it shows |
|---|---|
| [pipeline](pipeline.svg) | raw datasets → interim → calibration and glove baselines → pooled band → indexes → pretraining → training → test |
| [virtual_band](virtual_band.svg) | real electrodes of five datasets at their calibrated placements, the 8-electrode virtual ring, one resampling matrix |
| [calibration](calibration.svg) | a session's movement covariances, the baseline templates, the rotation search, every dataset's placement, the scores |
| [kinematics](kinematics.svg) | glove corrections (gain + offset, offset only), the rules per joint, angle → 0–1 label, what each dataset keeps |
| [model](model.svg) | SpatialConv → S5Block × 2 → head, one window through it; S5's shared state |
| [training](training.svg) | sampling weights, the pretraining objective, a training window, the learning-rate schedules, model selection |

Signals are synthetic sketches unless a caption says otherwise. The real numbers (calibration baseline, placements,
placement scores, DB7 glove fit, electrode layouts, the DB8 band matrix, index shares) are in `values.typ`, generated
from the built data by `python docs/diagrams/values.py` (from the repo root, after `dvc pull`).
