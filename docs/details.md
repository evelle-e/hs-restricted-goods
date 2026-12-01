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
  the same rows. Validation chooses epochs, thresholds and blend weights; the test set is used once, at the end.
- **Step-2 training pool:** chapters 84/85/88/90 plus a 10% sample of other chapters. Step 1 sends about 48% of all
  products to step 2, so step 2 must also have seen ordinary products from other chapters.
- **Stable hashing:** the chapter model uses `zlib.crc32`, not Python's `hash()`, so the saved model gives the same
  predictions after a restart.

About 1.2% of rows are listed, so accuracy is meaningless (answering "never listed" scores 98.8%). The main metric is
**PR-AUC**: how well listed items are ranked above the rest.

## All results (test set)

**Step 1, chapter model** (`2_chapter_model.ipynb`): top-1 83.5%, top-3 93.1%. The step-1 filter (top-3 contains
84/85/88/90) loses 9 of the 1,103 listed test items (0.8%).

**Step 2 on its own** (18,549 test items truly from chapters 84/85/88/90, 1,103 listed):

| Model | PR-AUC | F1 | Caught | False alarms |
|---|---|---|---|---|
| One-step TF-IDF (trained on all products) | 0.636 | 59.4% | 654 | 444 |
| Step-2 TF-IDF (baseline) | 0.684 | 63.6% | 660 | 313 |
| BiGRU (RNN) from scratch | 0.697 | 65.9% | 708 | 339 |
| Transformer from scratch | 0.634 | 61.0% | 632 | 338 |
| DistilBERT fine-tuned | 0.740 | 69.8% | 711 | 222 |
| DistilBERT + TF-IDF blend (50/50) | 0.769 | 70.4% | 766 | 306 |
| Multi-task DistilBERT | 0.748 | 69.1% | 720 | 262 |

**Whole system** (all 89,660 test products, 1,103 listed):

| Model | PR-AUC | F1 | Caught | False alarms |
|---|---|---|---|---|
| One-step TF-IDF + char blend (baseline) | 0.632 | 60.6% | 669 | 435 |
| Step 1 → BiGRU (RNN) | 0.627 | 61.8% | 662 | 376 |
| Step 1 → DistilBERT | 0.683 | 66.1% | 697 | 310 |
| Step 1 → DistilBERT + TF-IDF blend | 0.719 | 67.4% | 725 | 324 |
| Multi-task DistilBERT | 0.722 | 67.6% | 720 | 306 |
| **Multi-task + linear blend, 60/40 (final)** | **0.744** | **68.4%** | **724** | **289** |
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

**Why the RNN beats the scratch Transformer:** descriptions are short (median 16 word pieces), and with only ~200k
examples the RNN's built-in assumption that word order matters locally is a useful head start. A Transformer has to
learn those patterns from data, which is why it needs pretraining (DistilBERT) to pull ahead. Neither from-scratch model
gets far past the linear baseline (RNN +0.013, Transformer −0.050): on this task, **pretraining matters more than the architecture**.

## Alibaba listings

632 e-commerce listings with expert 10-digit codes: a different source and writing style, never used for training.
Final multi-task model, run with `python scripts/alibaba_eval.py . demo/model` on CPU.

| Text given to the model | Chapter top-1 / top-3 | Heading top-1 / top-3 | Listed caught |
|---|---|---|---|
| Customs test set (5,000 random rows, for reference) | 81.8% / 91.3% | 68.1% / 80.1% | 44/60 |
| Alibaba: title + categories | 67.2% / 88.0% | 48.7% / 70.7% | 10/15 |
| Alibaba: + product attributes (material, type, use…) | 69.5% / 90.5% | 48.3% / 72.6% | 10/15 |

Adding attributes helps chapter accuracy a little but not heading accuracy (it fixed 22 headings and broke 25), most
likely because the model never saw attributes in training. Weakest categories: car parts (43% chapter) and computer &
office (47%). Strongest: hair extensions (100%), luggage & bags (93%), shoes (91%).

## Training runs

- **Step-2 Transformers** (`4_step2_transformer.ipynb`; training log in `training_logs/`): 204,740 training rows,
  4 epochs, best epoch on validation (DistilBERT epoch 3, about 41 min on a Colab T4). An earlier run with 60k
  unlisted rows and 2 epochs gave DistilBERT 0.670 and the scratch Transformer 0.572, so using all the data mattered.
- **RNN** (`4b_rnn.ipynb`): same 204,740 rows, 4.1M parameters, up to 10 epochs with early stopping (2 epochs without
  improvement). Validation PR-AUC by epoch: 0.527, 0.629, 0.650, 0.666, **0.689**, 0.687, 0.685, so epoch 5 was kept and
  training stopped after epoch 7 (21 minutes on a laptop CPU). A first run capped at 4 epochs gave 0.685 on test.
  The RNN gets more epochs than the Transformers (4) because each epoch is far cheaper; every model's best epoch is
  chosen on validation. **Caveat:** the scratch Transformer's validation score was still rising at its 4th and last
  epoch (0.506, 0.565, 0.603, 0.611), so it might gain from more epochs too. At the same 4 epochs the RNN was already
  ahead (validation 0.669 vs 0.611; test 0.685 vs 0.634), so the ranking is not just down to longer training. More
  epochs gave the RNN +0.012 on test; the gap to the scratch Transformer is 0.063, so extra epochs are very unlikely to
  change the order. (The last epoch's small gain is partly the learning-rate schedule, which decays to zero by then.)
- **Multi-task** (`5_multitask_transformer.ipynb`; training log in `training_logs/`): all 717k training rows,
  2 epochs, about 78 min on a T4. Loss weights: chapter 1, heading 1, listed 5.

The notebooks in `notebooks/` are the runs with the final results (the Transformer ones load the trained weights with
`LOAD_SAVED = True`); `notebooks/training_logs/` holds the runs that show the training itself.

## Known limits

- **Rare products:** in the two-step DistilBERT, "FPGA chip" scores only 3.9% (8542.39 is listed), because the
  training data has just 10 FPGA rows. The multi-task model fixes this one (87%).
- **Headings can be wrong even when the verdict is right:** "Digital storage oscilloscope" is flagged correctly but
  gets heading 8486 instead of 9030. The predicted heading is a hint, not an official classification.
- **HS updates:** "Quadcopter drone with HD camera" gets heading 8802 instead of 8806 (a heading added in 2022) and is
  not flagged (30%).
- **Single seed, noisy labels, US data scored against an EU list**, and only 15 listed items among the Alibaba listings.
- Thresholds and blend weights were chosen on validation, but trying several systems on the same test set still adds
  a little optimism (about 0.01–0.02 PR-AUC).
