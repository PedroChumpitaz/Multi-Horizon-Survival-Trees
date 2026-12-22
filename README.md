# Multi-Horizon Survival Trees

A GPU-accelerated framework for learning a single interpretable decision tree across multiple survival prediction horizons.

**Paper:** [Learning One Decision Tree Across Survival Prediction Horizons](https://openreview.net/forum?id=DVjZJaWXL1)<br>
**Authors:** Pedro Chumpitaz-Flores and Oscar Miranda<br>
**Venue:** Transactions on Machine Learning Research (TMLR), 2026

## Installation

**Requirements:** Python 3.11+, C++17, and CUDA Toolkit.

```bash
pip install -r requirements.txt
make
```

## Usage

```bash
# Prepare datasets
python scripts/prepare_data.py

# Run benchmarks
python scripts/benchmark.py

# Run simulations
python scripts/simulation.py
```

## Computational Performance

CPU and GPU optimization times across ten survival datasets.

**CPU:** Intel Xeon @ 2.20 GHz (12 logical CPUs)<br>
**GPU:** NVIDIA A100-SXM4 80 GB

| Dataset | Samples | CPU (s) | GPU (s) | Speedup |
|---|---:|---:|---:|---:|
| veteran | 137 | 0.015 | 0.353 | 0.04× |
| Pbc3 | 349 | 7.827 | 0.467 | **16.75×** |
| Rossi | 432 | 0.021 | 0.355 | 0.06× |
| whas500 | 461 | 6.216 | 0.466 | **13.33×** |
| GBSG2 | 686 | 5.522 | 0.440 | **12.54×** |
| colon | 929 | 0.152 | 0.371 | 0.41× |
| TRACE | 1,878 | 55.58 | 0.87 | **64.03×** |
| Aids2 | 2,839 | 0.178 | 0.381 | 0.47× |
| Framingham | 4,699 | 36.434 | 0.965 | **37.77×** |
| flchain | 7,874 | 336.313 | 2.116 | **158.96×** |

## Citation

```bibtex
@article{chumpitaz-flores2026learning,
  title   = {Learning One Decision Tree Across Survival Prediction Horizons},
  author  = {Pedro Chumpitaz-Flores and Oscar Miranda},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  issn    = {2835-8856},
  url     = {https://openreview.net/forum?id=DVjZJaWXL1}
}
```

## Acknowledgments

The GPU acceleration strategy was inspired by the work of Lucas, Meng, and Mazumder (2026), [*A GPU-accelerated Nonlinear Branch-and-Bound Framework for Sparse Linear Models*](https://arxiv.org/abs/2602.04551).
