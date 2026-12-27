# Cross-plane generalisation of multi-task brain tumour models on BRISC 2025

Code for a leave-one-plane-out study on BRISC 2025. A ResNet-34 / U-Net multi-task
network is trained on two imaging planes and tested on the third. Each model is
compared with a size-matched model trained on all three planes. Training images that
are near-duplicates of test images are removed first.

## What is in this repository
| File | Purpose |
| --- | --- |
| `prepare.py` | Indexes the images, finds near-duplicates, writes `index.csv` and `table1_screening.json` |
| `train.py` | Trains and tests one configuration |
| `run_all.py` | Runs all 45 configurations (15 per seed, 3 seeds) |
| `analyze.py` | Builds the tables and Figure 2 from finished runs |
| `make_figures.py` | Builds the image figures (Figures 1 and 3) |

The BRISC 2025 images are not included. Download them yourself (see below).

## Setup
Tested with Python 3.11, `torch 2.14.1` and `torchvision 0.29.1` (CUDA 13 build) on one
NVIDIA RTX 5060 Laptop GPU under Windows. Any recent PyTorch with CUDA should work.

    pip install -r requirements.txt

Download BRISC 2025 from https://zenodo.org/records/17524350, unzip it, and note the folder.
Check the dataset licence before redistributing any images.

## Reproduce the study
Run the commands in this order from the repository folder.

    python prepare.py --data /path/to/brisc2025 --out index.csv --max-hamming 4
    python train.py --index index.csv --epochs 2 --seed 9 --out trial
    python run_all.py --index index.csv
    python analyze.py --index index.csv --runs runs --out results
    python make_figures.py --index index.csv --runs runs --out results

- `--max-hamming 4` is the duplicate threshold used in the paper (4 bits of a 64-bit hash).
- The second command is a 2-epoch check that everything works. Its numbers are not results.
- `run_all.py` skips finished runs, so it can be restarted after an interruption.
- Expect about one hour per run on a laptop GPU, so the full study takes more than a day.
  On Windows, add `--workers 0` to `train.py` if data loading fails.
- Seeds 0, 1 and 2 are used. Results will differ slightly on other hardware.

## Settings
ResNet-34 encoder (ImageNet weights), U-Net decoder, linear four-class head.
Loss = BCE + Dice + 0.5 x cross-entropy. AdamW, learning rate 3e-4, weight decay 1e-4,
cosine decay, batch size 16, 40 epochs, 256 x 256 input. The checkpoint with the best
validation score is kept. The test set never influences model selection.

## Outputs and where they appear in the paper
| File | Paper |
| --- | --- |
| `table1_screening.json` (next to `index.csv`) | Table 1 |
| `results/table2_ablation.csv` | Table 2 |
| `results/table3_dice_unseen_plane.csv` | Table 3 |
| `results/table4_macro_f1.csv` | Table 4 |
| `results/table5_subgroups.csv` | Table 5 |
| `results/fig1_plane_gap.png` | Figure 2 |
| `results/fig_dataset.png` | Figure 1 |
| `results/fig_examples.png` | Figure 3 |
| `results/headline.json` | Abstract and Discussion |

## Limits
BRISC 2025 carries no patient identifiers, so the duplicate screening reduces leakage but
cannot prove patient-level independence.
