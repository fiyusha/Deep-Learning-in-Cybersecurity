# Deep Learning in Cybersecurity - Assignment 1 (CIC-IDS2017)

Leakage-free network intrusion detection on CIC-IDS2017: Logistic Regression, HistGradientBoosting and a PyTorch MLP.
Team: Ayanat Shaidakhova (Parts A, B, D2), Ramina Bekina (Parts C, D1, D3). Course: DLC, AITU, 2026-27.

## Structure
| Folder | Content | Author |
|---|---|---|
| `partA/` | cleaning, leakage audit, group split, preprocessing, `common.py` | Ayanat |
| `partB/` | Logistic Regression, HistGradientBoosting, ablation | Ayanat |
| `partC/` | PyTorch MLP | Ramina |
| `partD/` | D2 shift table, D1 table, D3 error analysis | Ayanat / Ramina |
| `timing/` | final CPU timing of all three models (`timing_cpu.py`) | Ayanat |

(Part C and the D2 notebook are to be added by the authors as exported from Kaggle.)

## How it runs
All notebooks run on Kaggle. Part A writes the preprocessed splits to a private Kaggle Dataset (`dlc-a1-data`); the other notebooks read it.
The data are **not** stored in this repository (CIC-IDS2017 is large and public: https://www.unb.ca/cic/datasets/ids-2017.html).

Shared rules: seeds 42 / 1024 / 2026; threshold = maximum recall at validation FPR <= 1%, frozen for test and shift; Bot is held out as the shift slice.
