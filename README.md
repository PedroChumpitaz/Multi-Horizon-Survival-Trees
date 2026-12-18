# Multi-Horizon Survival Trees

Python and C++/CUDA implementation of [Learning One Decision Tree Across Survival Prediction Horizons](https://openreview.net/forum?id=DVjZJaWXL1) (TMLR).

Linux · Python 3.11–3.12 · CUDA

```sh
pip install -r requirements.txt
python scripts/prepare_data.py
make
python scripts/benchmark.py
python scripts/simulation.py
```

## Acknowledgments

The GPU acceleration strategy was inspired by the work of Lucas, Meng, and Mazumder (2026), [*A GPU-accelerated Nonlinear Branch-and-Bound Framework for Sparse Linear Models*](https://arxiv.org/abs/2602.04551).
