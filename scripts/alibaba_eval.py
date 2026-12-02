"""Evaluate the saved multi-task DistilBERT on the 632 Alibaba listings (CPU is fine).

Usage (from the repo root): python scripts/alibaba_eval.py . multitask_models [--test-sample 5000]
Needs: torch, transformers, scikit-learn, pandas. Runs on CPU in a few minutes.
Reports chapter / heading accuracy and listed results for title+categories vs title+categories+attributes,
plus heading accuracy on a random sample of the customs test set for reference.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from transformers import AutoModel, AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
argv = sys.argv[1:]
TEST_SAMPLE = 5000
if "--test-sample" in argv:
    i = argv.index("--test-sample")
    TEST_SAMPLE = int(argv[i + 1])
    del argv[i:i + 2]
args = argv
PROJECT = Path(args[0])
MODEL_DIR = Path(args[1]) if len(args) > 1 else PROJECT / "multitask_models"
torch.manual_seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))

cfg = json.loads((MODEL_DIR / "config.json").read_text())
CHAPTERS, HEADINGS, HP_CHAPTERS = cfg["chapters"], cfg["headings"], cfg["hp_chapters"]
TH_LISTED = cfg["thresholds"]["p_mt"]
MAX_LEN = cfg["max_len"]
print(f"Model: {MODEL_DIR / 'multitask_best.pt'} | {len(CHAPTERS)} chapters, {len(HEADINGS)} headings | "
      f"listed threshold {TH_LISTED:.3f}")

HS_CODE_RE = re.compile(
    r"(?i)\b(?:hs|hsn|hts|htsus|tariff|heading|subheading|chapter|code|ode)\b\W{0,3}\d{2,4}(?:[ .]?\d{2,4}){0,3}"
    r"|(?<!\d)\d{4}[ .]\d{2}(?:[ .]\d{2,4}){0,2}(?!\d)"
    r"|(?<!\d)\d{6}(?:\d{2}|\d{4})?(?!\d)"
    r"|(?<![\d.,])\d{4}(?![\d,]|\.\d)"
)


def strip_codes(text):
    return re.sub(r"\s+", " ", HS_CODE_RE.sub(" ", str(text))).strip()


class MultiTaskDistilBert(nn.Module):
    def __init__(self, n_chapters, n_headings, name, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.chapter_head = nn.Linear(hidden, n_chapters)
        self.heading_head = nn.Linear(hidden, n_headings)
        self.listed_head = nn.Linear(hidden, 1)

    def forward(self, ids, mask):
        h = self.drop(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        return self.chapter_head(h), self.heading_head(h), self.listed_head(h).squeeze(-1)


tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
model = MultiTaskDistilBert(len(CHAPTERS), len(HEADINGS), cfg["model_name"])
model.load_state_dict(torch.load(MODEL_DIR / "multitask_best.pt", map_location="cpu"))
model.eval()


@torch.no_grad()
def predict_full(texts, batch_size=64):
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])
    ch_probs = np.empty((len(texts), len(CHAPTERS)), dtype=np.float32)
    hd_top3 = np.empty((len(texts), 3), dtype=np.int64)
    listed = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([texts[i] for i in idx], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
        c, h, l = model(enc["input_ids"], enc["attention_mask"])
        ch_probs[idx] = torch.softmax(c, dim=-1).numpy()
        hd_top3[idx] = torch.topk(h, 3, dim=-1).indices.numpy()
        listed[idx] = torch.sigmoid(l).numpy()
    return ch_probs, hd_top3, listed


SKIP_KEYS = {"origin", "place of origin", "brand name", "measurement unit", "each pack", "sold in", "package weight",
             "hign-concerned chemical", "cn", "is_customized", "model number", "item weight"}


def attr_text(raw):
    try:
        attrs = json.loads(raw)
    except Exception:
        return ""
    parts = []
    for k, v in attrs.items():
        key, val = k.strip(), str(v).strip()
        if (key.lower() in SKIP_KEYS or key.lower().startswith("package size") or not val
                or val.lower() in ("none", "null", "no", "n/a") or re.fullmatch(r"[\d.,\s*xX-]+", val)):
            continue
        parts.append(f"{key}: {val}")
    return "; ".join(parts)


def evaluate(texts, true_ch, true_hd, y, label):
    t0 = time.time()
    ch_p, hd3, ls_p = predict_full(texts)
    ch3 = np.array(CHAPTERS)[np.argsort(ch_p, axis=1)[:, ::-1][:, :3]]
    hd3 = np.array(HEADINGS)[hd3]
    pred = ls_p >= TH_LISTED
    row = {"Text given to the model": label, "Rows": len(texts),
           "Chapter top-1": np.mean(ch3[:, 0] == true_ch), "Chapter top-3": np.mean((ch3 == true_ch[:, None]).any(1)),
           "Heading top-1": np.mean(hd3[:, 0] == true_hd), "Heading top-3": np.mean((hd3 == true_hd[:, None]).any(1)),
           "Listed PR-AUC": average_precision_score(y, ls_p) if 0 < y.sum() < len(y) else np.nan,
           "Listed caught": f"{int((pred & (y == 1)).sum())}/{int(y.sum())}", "False alarms": int((pred & (y == 0)).sum())}
    print(f"  scored {len(texts):,} texts for '{label}' in {time.time() - t0:.0f}s")
    return row, hd3, ch3


hp = pd.read_csv(PROJECT / "data" / "high_priority.csv", dtype=str)
HP_CODES = set(hp["hs_code"].str.replace(r"\D", "", regex=True).str[:6])

# Alibaba listings
ext = [json.loads(line) for line in open(PROJECT / "data" / "test_data.jsonl", encoding="utf-8")]
codes = [str(r["hs_code"]).zfill(10) for r in ext]
ext_ch = np.array([c[:2] for c in codes])
ext_hd = np.array([c[:4] for c in codes])
ext_y = np.array([c[:6] in HP_CODES for c in codes], dtype=int)
titles = [strip_codes(" ".join(str(r.get(k) or "") for k in (
    "product_name", "cate_lv1_desc", "cate_lv2_desc", "cate_lv3_desc", "cate_lv4_desc", "cate_lv5_desc"))) for r in ext]
with_attrs = [strip_codes(t + ". " + attr_text(r["product_attributes"])) for t, r in zip(titles, ext)]

rows = []
# Customs test set sample for reference
combined = pd.read_csv(PROJECT / "data" / "combined.csv", dtype=str).dropna(subset=["item_description", "hs_code"])
test = combined[combined["split"] == "test"]
if TEST_SAMPLE and len(test) > TEST_SAMPLE:
    test = test.sample(n=TEST_SAMPLE, random_state=0)
r, _, _ = evaluate(test["item_description"].tolist(), test["hs_code"].str[:2].to_numpy(),
                   test["hs_code"].str[:4].to_numpy(), (test["bool"].str.lower() == "true").astype(int).to_numpy(),
                   f"Customs test set (random {len(test):,})")
rows.append(r)
r_base, hd_base, ch_base = evaluate(titles, ext_ch, ext_hd, ext_y, "Alibaba: title + categories")
rows.append(r_base)
r_attr, hd_attr, ch_attr = evaluate(with_attrs, ext_ch, ext_hd, ext_y, "Alibaba: title + categories + attributes")
rows.append(r_attr)

table = pd.DataFrame(rows).set_index("Text given to the model")
pct = ["Chapter top-1", "Chapter top-3", "Heading top-1", "Heading top-3"]
shown = table.copy()
for c in pct:
    shown[c] = (shown[c] * 100).map("{:.1f}%".format)
shown["Listed PR-AUC"] = shown["Listed PR-AUC"].map("{:.3f}".format)
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print("\n", shown.to_string(), "\n")

b, a = hd_base[:, 0], hd_attr[:, 0]
changed = b != a
fixed, broken = changed & (a == ext_hd), changed & (b == ext_hd)
print(f"Attributes changed the top heading for {changed.sum()} of 632 listings: fixed {fixed.sum()}, broke {broken.sum()}.")
for i in np.flatnonzero(fixed)[:6]:
    print(f"  FIXED  true {ext_hd[i]} | before {b[i]} -> after {a[i]} | {with_attrs[i][:150]}")
for i in np.flatnonzero(broken)[:4]:
    print(f"  BROKE  true {ext_hd[i]} | before {b[i]} -> after {a[i]} | {with_attrs[i][:150]}")

# Per Alibaba category: where does the model do well or badly?
cat = pd.DataFrame({"category": [r.get("cate_lv1_desc") or "?" for r in ext], "ch_ok": ch_attr[:, 0] == ext_ch,
                    "hd_ok": hd_attr[:, 0] == ext_hd})
per_cat = cat.groupby("category").agg(n=("ch_ok", "size"), chapter_top1=("ch_ok", "mean"), heading_top1=("hd_ok", "mean"))
per_cat = per_cat[per_cat["n"] >= 15].sort_values("n", ascending=False)
print("\nBy Alibaba top-level category (with attributes, categories with 15+ listings):")
print(per_cat.to_string(formatters={"chapter_top1": "{:.0%}".format, "heading_top1": "{:.0%}".format}))

out = PROJECT / "docs" / "alibaba_eval_results.csv"
table.to_csv(out)
print(f"\nSaved {out}")
