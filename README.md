# Cross-plane study on BRISC 2025

## Setup
Python 3.10 or newer and an NVIDIA GPU.

    pip install -r requirements.txt

Download BRISC 2025 from https://zenodo.org/records/17524350 and unzip it.

## Run
    python prepare.py --data /path/to/brisc2025 --out index.csv
    python train.py --index index.csv --epochs 2 --seed 9 --out trial   # quick check
    python run_all.py --index index.csv                                  # 45 runs
    python analyze.py --index index.csv --runs runs --out results

`run_all.py` skips finished runs, so it can be restarted after an interruption.
On Windows, add `--workers 0` if data loading fails.

## Outputs and where they go in the paper
| File | Paper |
| --- | --- |
| table1_screening.json (next to index.csv) | Table 1 |
| results/table2_ablation.csv | Table 2 |
| results/table3_dice_unseen_plane.csv | Table 3 |
| results/table4_macro_f1.csv | Table 4 |
| results/fig1_plane_gap.png | Figure 1 |
| results/table5_subgroups.csv | Table 5 |
| results/headline.json | Abstract |

## Before trusting the numbers
- Open a few duplicate groups from index.csv and look at them. Adjust `--max-hamming` if needed.
- Choose settings on validation results only, never on test results.
