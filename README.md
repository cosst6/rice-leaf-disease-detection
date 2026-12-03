# Rice Leaf Disease Detection Across Datasets with Attention-Based Explainability

Final-year B.Tech CSE project (Pandit Deendayal Energy University, 2026) by Chirag Sinha.

Rice disease models often report about 99% accuracy, but they are usually tested on photos from the same dataset, often with near-duplicate copies in both training and test sets. This project tests models honestly across datasets and measures where they look.

## Results

| What | Result |
|---|---|
| Leak-free benchmark | 1,413 images, 4 image domains, 7 diseases; near-duplicates grouped so they never cross a split |
| Effect of duplicates | On the thesis set with its rotated copies, a random split scored 98.7%; keeping copies together gave 93.9% (4.8 points from copies alone) |
| Same-dataset accuracy (Dhan-Shomadhan, 5 diseases, grouped 5-fold CV) | Baseline 67.2% → 74.6% with test-time augmentation and fusing 6 models → 81.5% fine-tuned |
| Cross-dataset accuracy (mean of 4 train-on-one, test-on-another pairs) | 53.7% → 69.4% with per-dataset standardisation and self-training, no new labels; gain above zero on all 4 pairs (paired bootstrap, 95%) |
| Explainability | ViT-B/16 put 3.36× more attention on the leaf than an even spread; its hottest point fell on the leaf in 90.5% of images; maps passed a random-weight sanity check |
| Surprise | The fine-tuned model had the best same-dataset accuracy, but on new photos its attention moved to the background (leaf focus 0.68×) |

### Cross-dataset pairs

| Train → test | Test images | Baseline | Proposed | Gain (95% interval) |
|---|---|---|---|---|
| White → field (5 diseases) | 337 | 24.3% | 40.7% | +16.3 (+9.8 to +22.8) |
| Field → white (5 diseases) | 685 | 35.5% | 49.6% | +14.2 (+9.3 to +18.8) |
| Thesis → UCI (2 diseases) | 77 | 87.0% | 97.4% | +10.4 (+2.6 to +18.2) |
| UCI → thesis (2 diseases) | 196 | 67.9% | 89.8% | +21.9 (+13.8 to +29.6) |

Baseline = frozen EfficientNet-B0 features + logistic regression.

## Method

1. **De-duplicate:** a 17×17 difference hash in 8 orientations finds near-copies (flips, rotations, re-saves); copy groups never cross a split.
2. **Extract features:** 6 ImageNet models (EfficientNet-B0/B3, ResNet-50, DenseNet-121, MobileNetV3-L, ViT-B/16), 224×224 input, 4-view test-time augmentation; features fused.
3. **Classify and adapt:** logistic regression, per-dataset standardisation, and self-training on confident predictions (30 → 50 → 70%).
4. **Explain:** Grad-CAM for CNNs and gradient-weighted attention rollout for ViT, a leaf-focus ratio and a pointing test over whole test sets, a background-replacement test, and a random-weight sanity check.

Everything ran on a CPU (2 cores, 8 GB RAM).

## Code

| File | What it does |
|---|---|
| `src/rice_dataset_tools.py` | Finds near-duplicate images and makes leak-free splits |
| `src/prep_pilot.py` | Builds the image manifest for the experiments |
| `src/exp_lib.py` | Shared code: benchmarks, feature cache, evaluation |
| `src/e05_heads_fusion.py` | Feature fusion across models |
| `src/e06_07_finetune.py` | Fine-tuning experiments |
| `src/e08_background.py` | Background-replacement test |
| `src/e09_10_adapt.py` | Label-free adaptation (standardisation, self-training) |
| `src/e11_combo.py` | Final combined pipeline |
| `src/xai_lib.py`, `src/xai_run.py`, `src/xai_finetune.py`, `src/xai_gallery.py`, `src/xai_splits.py` | Grad-CAM, ViT attention, leaf-focus metrics, heatmap galleries |
| `src/rice_notsure.py` | Earlier exploration script |
| `src/make_notebook.py`, `src/make_full_notebook.py` | Generate Colab notebooks of the pipeline |

The scripts were written for one machine, so file paths at the top of each script need changing before running.

## Data

Public datasets only, not included here: Dhan-Shomadhan (Mendeley Data, doi:10.17632/znsxdctwtt.1), RiceDiseases-DataSet (github.com/aldrin233/RiceDiseases-DataSet), and UCI Rice Leaf Diseases (doi:10.24432/C5R013).

Tools: Python, PyTorch, timm, scikit-learn, OpenCV, NumPy, Matplotlib.
