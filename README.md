# HS Chapter → High-Priority Goods Classifier

Given a product description, the system decides whether the item is on the **EU Common High Priority Items list**
(50 six-digit HS codes, dual-use goods restricted for export to Russia). It works in two steps:

1. **Step 1: chapter model** (`classifier_02.ipynb`) predicts the HS chapter (first two digits).
2. **Step 2: high-priority model** (`step2_transformer.ipynb`) checks whether the item is on the list. It only runs
   when one of step 1's top-3 chapters is 84, 85, 88 or 90, because all 50 listed codes are in those chapters.

The step-2 models are a **Transformer built from scratch** and a **fine-tuned DistilBERT**. They're compared with a
**linear TF-IDF baseline** (`binary_classifier_01.ipynb`) on exactly the same test rows.

**Try it:** the live demo is in [`demo/`](demo/) (see "Live demo" below).

## Files

| File | What it is |
|---|---|
| `data_cleaning.ipynb` | Builds `combined.csv` from the three sources in `data/`. Adds the shared `split` and `step2_pool` columns. |
| `classifier_02.ipynb` | Step 1: chapter model (linear TF-IDF + fastText-style, blended). Writes `hs_chapter_ensemble.npz` and `step1_top3.csv`. |
| `binary_classifier_01.ipynb` | Baseline: linear TF-IDF high-priority models (one-step and step-2 versions). Writes `high_priority_ensemble.npz` and `baseline_probs.csv`. |
| `step2_transformer.ipynb` | Step 2: from-scratch Transformer and DistilBERT, a DistilBERT + TF-IDF blend, comparisons, failures. **Colab GPU.** |
| `multitask_transformer.ipynb` | Final model: one DistilBERT with three heads (chapter, heading, listed), blended with the linear baseline. **Colab GPU.** |
| `results/` | The executed Colab notebooks with all outputs, the inspection-budget chart, and the Alibaba results. |
| `demo/` | Streamlit app running the final model on CPU. |
| `alibaba_eval.py` | Evaluates the final model on the 632 Alibaba listings (CPU). |
| `download_large_files.py` | Fetches the files too big for GitHub from Hugging Face. |
| `step1_top3.csv`, `baseline_probs.csv` | Outputs passed between notebooks (step-1 top-3 chapters; baseline scores per row). |
| `data/` | `products.csv`, `cross_rulings_filtered.json`, external test set `test_data.jsonl`, the list `high_priority.csv` and its PDF. |

**Large files** (over GitHub's 100 MB limit) are on Hugging Face:
[evellee/hs-restricted-goods-distilbert](https://huggingface.co/evellee/hs-restricted-goods-distilbert).
They are `multitask_best.pt` (final model, 270 MB), `combined.csv` (cleaned dataset, 896,595 rows),
`data/trained.csv` (raw source) and `hs_chapter_ensemble.npz` (chapter model). Get them with:

```
pip install huggingface_hub
python download_large_files.py          # everything, about 740 MB
python download_large_files.py demo     # only the demo model
```

## Live demo

```
cd demo
pip install -r requirements.txt
streamlit run app.py
```

The first start downloads the model from Hugging Face (270 MB, about a minute). After that it starts in about
10 seconds and answers instantly on a laptop CPU. It shows the top-3 chapters and headings, the Transformer,
baseline and final scores, the listed codes under the predicted heading, and the words that moved the linear model.
"Several products" scores a list and sorts it the way an officer would inspect. The sidebar slider changes the
threshold (default 0.345, chosen on validation).

## How to re-run the notebooks

**Locally (CPU, about 15 minutes in total)**, after `python download_large_files.py`, in this order:
1. `data_cleaning.ipynb`
2. `classifier_02.ipynb`
3. `binary_classifier_01.ipynb`

**On Google Colab (T4 GPU):** make a folder `colab_step2` at the top of "My Drive" containing the two Transformer
notebooks, `combined.csv`, `step1_top3.csv`, `baseline_probs.csv`, `data/high_priority.csv` and `data/test_data.jsonl`.
Open a notebook, choose Runtime → Change runtime type → T4 GPU, then Run all.
- `step2_transformer.ipynb`: about 40 minutes. Set `LOAD_SAVED = True` in Cell 1 to reuse saved models.
- `multitask_transformer.ipynb`: about 80 minutes; needs `step2_scores.csv` from the step-2 notebook. If Colab
  disconnects, Run all again: it resumes after the last finished epoch.

## Design decisions and data fixes

- **One shared train / validation / test split (80/10/10):** a `split` column in `combined.csv`. Validation chooses
  epochs and thresholds; the test set is used once, at the end.
- **Leading zeros restored:** `trained.csv` had lost the zero on chapter 01–09 codes (saved through Excel). This
  restored about 52,800 food and agriculture rows.
- **Invalid chapters removed:** US-only chapters 98/99 and the non-existent chapters 00/77.
- **Label leakage removed:** HS codes written inside descriptions are stripped (`8542.31`, `heading 8471`, bare 4-digit numbers
  like `8482`), both in training data and in new input at prediction time.
- **Near-duplicates removed:** shipping lines that differ only by PO numbers or weights are collapsed. Conflicting codes
  are resolved by majority.
- **Step-2 training pool:** chapters 84/85/88/90 plus a 10% sample of other chapters. Step 1 sends about 48% of all products to
  step 2, so step 2 must also have seen ordinary products from other chapters.
- **Stable hashing:** the chapter model uses `zlib.crc32`, not Python's `hash()`, so the saved model gives the same
  predictions after a restart.

## Results (test set)

| Model | Metric | Result |
|---|---|---|
| Chapter model (step 1) | Top-1 / top-3 accuracy | 83.5% / 93.1% |
| Step-1 filter (top-3 contains 84/85/88/90) | Listed items lost | 9 of 1,103 (0.8%) |
| High priority, one-step TF-IDF + char blend | PR-AUC / F1 | 0.632 / 60.6% |
| Step 2 only, one-step TF-IDF on chapters 84/85/88/90 | PR-AUC / F1 | 0.636 / 59.4% |
| Step 2 only, step-2 TF-IDF baseline | PR-AUC / F1 | 0.684 / 63.6% |
| Step 2 only, Transformer from scratch | PR-AUC / F1 | 0.634 / 61.0% |
| Step 2 only, **DistilBERT** | PR-AUC / F1 | **0.740 / 69.8%** (711 caught, 222 false alarms vs baseline 660 / 313) |
| Whole system, best one-step baseline (TF-IDF + char blend) | PR-AUC / F1 | 0.632 / 60.6% (669 caught, 435 false alarms) |
| Whole system, step 1 → DistilBERT | PR-AUC / F1 | 0.683 / 66.1% (697 caught, 310 false alarms) |
| Step 2 only, **DistilBERT + TF-IDF blend (50/50)** | PR-AUC / F1 | **0.769 / 70.4%** (766 caught, 306 false alarms) |
| Whole system, **step 1 → DistilBERT + TF-IDF blend** | PR-AUC / F1 | **0.719 / 67.4%** (725 caught, 324 false alarms) |
| Whole system, **multi-task DistilBERT (one model)** | PR-AUC / F1 | **0.722 / 67.6%** (720 caught, 306 false alarms) |
| Whole system, **multi-task + linear (TF-IDF + char) blend, 60/40** (chosen on validation) | PR-AUC / F1 | **0.744 / 68.4%** (724 caught, 289 false alarms) |
| Whole system, multi-task + TF-IDF blend, 70/30 | PR-AUC / F1 | 0.741 / 68.4% (698 caught, 239 false alarms) |
| Step 2 only, multi-task DistilBERT | PR-AUC / F1 | 0.748 / 69.1% |
| Chapter, multi-task DistilBERT vs linear | Top-1 / top-3 | test 82.3% / 92.2% (linear 83.5% / 93.1%); external 67.2% / 88.1% (linear 64.9% / 85.4%) |

**In customs terms** (test set, inspecting the highest-ranked shipments first; chart in `results/inspection_budget.png`):

| Goal | Random | Linear baseline | Final model |
|---|---|---|---|
| Find 80% of restricted goods | inspect 80% of shipments | inspect 3.6% | **inspect 2.0%** |
| Find 90% of restricted goods | inspect 90% | inspect 8.8% | **inspect 4.2%** |
| Inspect 1% of shipments → found | 1% (11) | 55.5% (612) | **62.6% (690)** |
| Inspect 0.5% → share of inspections that hit | 1.2% | 85.3% | **93.1%** |

![Restricted goods found vs inspection effort](results/inspection_budget.png)

**Alibaba listings** (`data/test_data.jsonl`: 632 e-commerce listings with expert 10-digit codes, a different source
and writing style; multi-task model; run with `python alibaba_eval.py . demo/model` on CPU):

| Text given to the model | Chapter top-1 / top-3 | Heading top-1 / top-3 | Listed caught |
|---|---|---|---|
| Customs test set (5,000 random rows, for reference) | 81.8% / 91.3% | 68.1% / 80.1% | 44/60 |
| Alibaba: title + categories | 67.2% / 88.0% | 48.7% / 70.7% | 10/15 |
| Alibaba: + product attributes (material, type, use…) | 69.5% / 90.5% | 48.3% / 72.6% | 10/15 |

Adding attributes helps chapter accuracy a little but not heading accuracy (it fixed 22 headings and broke 25), most
likely because the model never saw attributes in training. Weakest Alibaba categories: car parts (43% chapter) and
computer & office (47%). Strongest: hair extensions (100%), luggage & bags (93%), shoes (91%).

Multi-task run: all 717k training rows, 2 epochs, about 78 min on a T4. Its heading head gets 69% top-1 out of 1,259 headings.
It also fixes the rare-item weakness: "FPGA chip" → chapter 85, heading 8542, high priority (87%).

Transformer results are from run 2 (`MAX_NEG_TRAIN = 200_000`, 4 epochs, best epoch chosen on validation:
DistilBERT epoch 3, about 41 min on a T4). Run 1 (60k unlisted rows, 2 epochs) gave DistilBERT 0.670 and from scratch 0.572,
so using all the training data mattered.

On the external e-commerce listings (`test_data.jsonl`, 632 rows, only 15 listed), the chapter model gets 64.9% top-1 /
85.4% top-3. For high priority, step 1 → DistilBERT catches 7/15, compared with 3–5/15 for the one-step baselines.

**Known weakness:** rare products. "FPGA chip" scores only 3.9% (8542.39 is listed), because the training data has
just 10 FPGA rows. Common items like ball bearings (500+ rows) score correctly.

## Demo examples

Checked examples: FPGA chip (60%, baseline 13%), ball bearings (96%), thermal camera (91%), CNC lathe (66%) are
flagged; a lithium battery listing (right heading 8507, not listed), desk lamp and coffee are not. Known demo failures:
"Digital storage oscilloscope" is flagged correctly but gets heading 8486 instead of 9030; "Quadcopter drone with HD
camera" gets chapter 88 but heading 8802 instead of 8806 and is not flagged (30%).

## Still to do

- [x] Run `step2_transformer.ipynb` on Colab and fill in the table above.
- [x] Run Cell 12b (DistilBERT + TF-IDF blend) with `LOAD_SAVED = True` and add the results above.
- [x] Run `multitask_transformer.ipynb` and compare it with the two-step system.
- [ ] Test 20–30 short demo-style phrases and choose demo examples that work.
- [x] Live demo: `demo/app.py` (Streamlit, final model).
- [x] Host the large files on Hugging Face Hub.
- [ ] Pick and explain five failures (Cell 13 of `step2_transformer.ipynb` lists candidates).
- [ ] Ask the lecturer whether fine-tuning a pretrained model counts as "building" the Transformer.
