# Details

Everything behind the summary in the [README](../README.md): how the data was prepared, every result, and the
known limits.

## Data and design decisions

**Sources** (`data/`): `products.csv` and `trained.csv` (product descriptions with HS codes), `cross_rulings_filtered.json`
(US customs rulings), `high_priority.csv` (the 50 listed six-digit codes, from the EU PDF in the same folder), and
`test_data.jsonl` (632 Alibaba listings with expert 10-digit codes, used only for testing).

`notebooks/1_data_cleaning.ipynb` combines them into `data/combined.csv` (896,595 rows):

- **Leading zeros restored:** `trained.csv` had lost the zero on chapter 01–09 codes (saved through Excel). This
  restored about 52,800 food and agriculture rows.
- **Invalid chapters removed:** US-only chapters 98/99 and the non-existent chapters 00/77.
- **Label leakage removed:** HS codes written inside descriptions are stripped (`8542.31`, `heading 8471`, bare
  4-digit numbers like `8482`), both in training data and in new input at prediction time.
- **Near-duplicates removed:** shipping lines that differ only by PO numbers or weights are collapsed. Conflicting
  codes are resolved by majority.
- **One shared train / validation / test split (80/10/10, seed 42):** a `split` column, so every notebook uses exactly
  the same rows. Within each run, validation chooses the best epoch, the threshold and the blend weight; the test set is
  never used for those choices. Epoch limits, learning rates and loss weights were set by hand.
- **Step-2 training pool:** chapters 84/85/88/90 plus a 10% sample of other chapters. Step 1 sends about 48% of all
  products to step 2, so step 2 must also have seen ordinary products from other chapters.
- **Stable hashing:** the chapter model uses `zlib.crc32`, not Python's `hash()`, so the saved model gives the same
  predictions after a restart.

About 1.2% of rows are listed, so accuracy is meaningless (answering "never listed" scores 98.8%). The main metric is
**PR-AUC**: how well listed items are ranked above the rest.

## All results (test set)

**Step 1, chapter model** (`2_chapter_model.ipynb`): top-1 83.5%, top-3 93.1%. The step-1 filter (top-3 contains
84/85/88/90) loses 9 of the 1,103 listed test items (0.8%).

**Step 2 on its own** (18,549 test items truly from chapters 84/85/88/90, 1,103 listed). All rows below were trained
on the same 204,740 step-2 training rows, except the first:

| Model | Parameters | PR-AUC | F1 | Caught | False alarms |
|---|---|---|---|---|---|
| One-step TF-IDF (trained on all products) | 0.2M | 0.636 | 59.4% | 654 | 444 |
| Step-2 TF-IDF (baseline) | 0.1M | 0.684 | 63.6% | 660 | 313 |
| BiGRU (RNN) from scratch | 4.1M | 0.697 | 65.9% | 708 | 339 |
| Transformer from scratch | 8.9M | 0.634 | 61.0% | 632 | 338 |
| DistilBERT fine-tuned | 66.4M | 0.740 | 69.8% | 711 | 222 |
| DistilBERT + TF-IDF blend (50/50) | | 0.769 | 70.4% | 766 | 306 |

**How big are these differences?** Resampling the test rows 1,000 times (bootstrap) gives a standard deviation of about
0.014 for one model's PR-AUC. For the RNN vs the step-2 TF-IDF, the 95% interval of the paired difference is -0.009 to
+0.033: it includes zero, so the two are on par. The larger gaps (DistilBERT vs the scratch models, the final model vs
the baseline) are well beyond this noise.

The multi-task DistilBERT scores 0.748 on the same step-2 rows, but it was trained on all 717,275 training rows, so it
isn't directly comparable with the table above.

**Whole system** (all 89,660 test products, 1,103 listed):

| Model | PR-AUC | F1 | Caught | False alarms |
|---|---|---|---|---|
| One-step TF-IDF + char blend (baseline) | 0.632 | 60.6% | 669 | 435 |
| Step 1 → BiGRU (RNN) | 0.627 | 61.8% | 662 | 376 |
| Step 1 → DistilBERT | 0.683 | 66.1% | 697 | 310 |
| Step 1 → DistilBERT + TF-IDF blend | 0.719 | 67.4% | 725 | 324 |
| Multi-task DistilBERT | 0.722 | 67.6% | 720 | 306 |
| **Multi-task + linear blend, 60/40 (final)** | **0.744** | **68.5%** | **727** | **293** |
| Multi-task + TF-IDF blend, 70/30 | 0.741 | 68.4% | 698 | 239 |

The multi-task model's chapter head: test 82.3% / 92.2% top-1 / top-3 (linear 83.5% / 93.1%). Its heading head gets
69% top-1 out of 1,259 headings on validation (68% on a random sample of 5,000 test rows).

**In customs terms** (inspecting the highest-ranked shipments first):

| Goal | Random | Linear baseline | Final model |
|---|---|---|---|
| Find 80% of restricted goods | inspect 80% of shipments | inspect 3.6% | **inspect 2.0%** |
| Find 90% of restricted goods | inspect 90% | inspect 8.8% | **inspect 4.2%** |
| Inspect 1% of shipments → found | 1% (11) | 55.5% (612) | **62.6% (690)** |
| Inspect 0.5% → share of inspections that hit | 1.2% | 85.3% | **93.1%** |

![Restricted goods found vs inspection effort](inspection_budget.png)

**Why the RNN beats the scratch Transformer** (0.697 vs 0.634, well beyond the noise): descriptions are short (median
16 word pieces), and with only ~200k examples the RNN's built-in assumption that word order matters locally is a useful
head start. A Transformer has to learn those patterns from data. Neither from-scratch model is clearly better than the
linear baseline (RNN on par, Transformer below); only the pretrained DistilBERT is. DistilBERT is also 7× larger than
the scratch Transformer, so pretraining and size can't be fully separated here, but size alone didn't help: the
scratch Transformer is larger than the RNN and worse.

## Alibaba listings

632 e-commerce listings with expert 10-digit codes: a different source and writing style, never used for training.
Chapter and heading come from the multi-task model (run with `python scripts/alibaba_eval.py . multitask_models` on CPU;
the "listed" column is the multi-task model on its own).

| Text given to the model | Chapter top-1 / top-3 | Heading top-1 / top-3 | Listed caught |
|---|---|---|---|
| Customs test set (5,000 random rows, for reference) | 81.8% / 91.3% | 68.1% / 80.1% | 44/60 |
| Alibaba: title + categories | 67.2% / 88.0% | 48.7% / 70.7% | 10/15 |
| Alibaba: + product attributes (material, type, use…) | 69.5% / 90.5% | 48.3% / 72.6% | 10/15 |

**Listed items** (only 15 among the 632, so treat these as rough): the final blend catches 7 (5 false alarms), the
multi-task model on its own 10 (7 false alarms), the linear baseline 3 (5 false alarms), and the two-step DistilBERT 7
(7 false alarms). On this different writing style the linear part of the blend hurts.

Adding attributes helps chapter accuracy a little but not heading accuracy (it fixed 22 headings and broke 25), most
likely because the model never saw attributes in training. Weakest categories: car parts (43% chapter) and computer &
office (47%). Strongest: hair extensions (100%), luggage & bags (93%), shoes (91%).

## Training runs

- **Step-2 Transformers** (`4_step2_transformer.ipynb`; training log in `training_logs/`): 204,740 training rows,
  4 epochs each, best epoch on validation. Scratch Transformer: learning rate 5e-4, batch 64, 7 min on a Colab T4
  (best epoch 4). DistilBERT: learning rate 3e-5, batch 32, 41 min (best epoch 3).
- **RNN** (`4b_rnn.ipynb`): same 204,740 rows, learning rate 2e-3, batch 256, up to 10 epochs with early stopping
  (2 epochs without improvement). Validation PR-AUC by epoch: 0.527, 0.629, 0.650, 0.666, **0.689**, 0.687, 0.685, so
  epoch 5 was kept and training stopped after epoch 7 (21 minutes on a laptop CPU).
  The RNN gets more epochs than the Transformers (4) because each epoch is far cheaper. **Caveat:** the scratch
  Transformer's validation score was still rising at its 4th and last epoch (0.506, 0.565, 0.603, 0.611), so it might
  gain from more epochs. After 4 epochs the RNN was already ahead on validation (0.666 vs 0.611), and from epoch 4 to its
  best epoch it gained 0.023, while the test gap between the two is 0.063, so more epochs are unlikely to change the
  order. (The small last gain is partly the learning-rate schedule, which decays to zero by the last epoch.)
- **Multi-task** (`5_multitask_transformer.ipynb`; training log in `training_logs/`): all 717k training rows,
  2 epochs, about 78 min on a T4. Loss weights: chapter 1, heading 1, listed 5. The results in notebook 5 come from a
  re-run on a laptop CPU with the trained model (`LOAD_SAVED = True`, 25 minutes). The first evaluation, on the Colab
  GPU in 16-bit precision, gave the same PR-AUC (0.744) with 724 caught and 289 false alarms instead of 727 and 293.

The notebooks in `notebooks/` are the runs with the final results (the Transformer ones load the trained weights with
`LOAD_SAVED = True`); `notebooks/training_logs/` holds the runs that show the training itself.

## Known limits

- **Rare products:** in the two-step DistilBERT, "FPGA chip" scores only 3.9% (8542.39 is listed), because the
  training data has just 10 FPGA rows. The multi-task model fixes this one (87%).
- **Headings can be wrong even when the verdict is right:** "Digital storage oscilloscope" is flagged correctly but
  gets heading 8486 instead of 9030. The predicted heading is a hint, not an official classification.
- **HS updates:** "Quadcopter drone with HD camera" gets heading 8802 instead of 8806 (a heading added in 2022). Its
  verdict, not listed (30%), is correct: 8806 is not on the list (only drone parts, 8807.30, are).
- **Single seed, no tuning, noisy labels, US data scored against an EU list**, and only 15 listed items among the
  Alibaba listings. Some labels look wrong (e.g. "cap" coded as 8532.24, a capacitor).
- **The models partly learn the data source:** some of the strongest linear features are document-format words such
  as `thi_document`, `ein_0` or `po_sku`, which say more about where a row comes from than about the product.
- **Near-duplicates:** duplicate removal compares letters only, so close variants can still end up in both training and
  test data.
- Thresholds and blend weights were chosen on validation, but comparing several systems on the same test set can still
  make the best result slightly optimistic.
