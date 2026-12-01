# Restricted Goods Detector

Given a product description, the model decides whether the item is on the **EU Common High Priority list**: 50
six-digit HS codes of dual-use goods (chips, bearings, navigation and measuring equipment…) restricted for export to
Russia. It also predicts the item's HS chapter and heading.

Group project for the course *Introduction to Deep Learning*. **Try it:** [live demo](#live-demo), runs on a laptop CPU.

## Results

The final model against the linear baseline, on 89,660 held-out test products (1,103 of them listed):

| | Baseline (linear) | Final model |
|---|---|---|
| PR-AUC | 0.632 | **0.744** |
| Listed items caught | 669 | **724** |
| False alarms | 435 | **289** |
| Shipments to inspect to find 90% of listed items | 8.8% | **4.2%** |

On 632 expert-coded Alibaba listings (a different source and writing style, never used in training), it gets the
chapter right for 67% and the exact heading for 49% (71% in its top 3).

All settings (epochs, thresholds, blend weights) were chosen on a separate validation set. Full tables, the data
cleaning and the known limits are in [docs/details.md](docs/details.md).

## How it works

**Data:** 896,595 product descriptions with HS codes (US customs rulings and shipping records), cleaned (HS codes
removed from the text, near-duplicates collapsed) and split once into train / validation / test (80/10/10).

**First design, two steps:** a linear model predicts the HS chapter; if one of its top 3 is 84, 85, 88 or 90 (the only
chapters with listed codes), a second model decides whether the item is listed. We compared architectures on that
second step, with the same data and the same 18,549 test items:

| Step-2 model | Type | PR-AUC |
|---|---|---|
| TF-IDF logistic regression (baseline) | linear | 0.684 |
| BiGRU, built from scratch | RNN | 0.697 |
| Transformer encoder, built from scratch | Transformer | 0.634 |
| DistilBERT, fine-tuned | pretrained Transformer | **0.740** |

Built from scratch, the RNN only just beats the linear baseline and the Transformer falls below it; the pretrained
Transformer is clearly ahead. On short product descriptions, **pretraining matters more than the architecture**.

**Final design, one model:** to avoid missing listed items, step 1 has to pass on about half of all products, so
step 2 also sees many items from other chapters. On all test products the two-step DistilBERT reaches 0.683. We
replaced both steps with one DistilBERT that learns three tasks at once, blended with the linear baseline (0.744):

```
product description ──► multi-task DistilBERT ──► chapter (96)    e.g. 85 Electrical machinery
                                               ├► heading (1,259) e.g. 8542 Integrated circuits
                                               └► listed? ──┐
                       linear baseline (TF-IDF) ────────────┴─► 60/40 blend ──► listed: yes / no
```

## Live demo

```
git clone https://github.com/evelle-e/hs-restricted-goods
cd hs-restricted-goods/demo
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads the model (270 MB) from
[Hugging Face](https://huggingface.co/evellee/hs-restricted-goods-distilbert); after that it starts in about
10 seconds. It shows the predicted chapters and headings, the model and baseline scores, and the listed codes under
the predicted heading. "Several products" scores a list and sorts it the way an officer would inspect.

## Repository

| Folder | What's in it |
|---|---|
| `notebooks/` | The project in order, each with its results: `1_data_cleaning` → `2_chapter_model` → `3_baseline` → `4_step2_transformer` → `4b_rnn` → `5_multitask_transformer` (final model). `training_logs/` has the Transformer training runs. |
| `demo/` | The Streamlit app. |
| `data/` | Raw data, the list of listed codes, and the files the notebooks pass to each other. |
| `models/` | The baseline model. |
| `docs/` | Full results, data decisions and limits (`details.md`), and the inspection chart. |
| `scripts/` | `download_large_files.py` (files over GitHub's 100 MB limit) and `alibaba_eval.py`. |

**To re-run the notebooks:** from the repo root, `pip install -r demo/requirements.txt scikit-learn scipy matplotlib`
and `python scripts/download_large_files.py` (about 740 MB from Hugging Face: the cleaned dataset, a raw source, the
chapter model and the final model). Notebooks 1–3 and 4b run on a CPU; 4 and 5 need a GPU (Google Colab T4).
