# EVREN Dual-Verifier Auto-Annotator

[![CI](https://github.com/kenantabak/evren-dual-verifier-auto-annotator/actions/workflows/ci.yml/badge.svg)](https://github.com/kenantabak/evren-dual-verifier-auto-annotator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Dual-architecture (**Domain Teacher Detector + GroundingDINO Zero-Shot Verifier**) consensus auto-annotation toolkit built for high-precision object detection dataset curation across the EVREN Computer Vision ecosystem (**400+ Grade-A datasets · 200+ models · 29+ HF models · 19+ HF datasets · 4 HF Spaces**).

## Quickstart

```bash
git clone https://github.com/kenantabak/evren-dual-verifier-auto-annotator.git
cd evren-dual-verifier-auto-annotator
pip install -e ".[dev]"
pytest -v
```

## Minimal Usage

```python
from dual_annotator.consensus import BoxPred, fuse_teacher_and_verifier

teacher = [BoxPred(cls=0, conf=0.88, xyxy=(10, 10, 120, 120))]
verifier = [BoxPred(cls=0, conf=0.72, xyxy=(12, 12, 118, 121))]
accepted = fuse_teacher_and_verifier(teacher, verifier, iou_thr=0.50)
print(accepted)
```

## Ecosystem Links
- **Hugging Face:** [huggingface.co/kenantabak](https://huggingface.co/kenantabak)
- **Dev.to Technical Articles (16/16):** [dev.to/kenantabak](https://dev.to/kenantabak)
