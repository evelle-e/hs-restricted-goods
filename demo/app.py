"""Live demo: is this product on the EU Common High Priority list?

Final model = multi-task DistilBERT (chapter, heading, listed heads) blended 60/40 in log-odds with the
one-step linear baseline (TF-IDF + char subwords). Runs on CPU.

Run from this folder:   streamlit run app.py
"""
import json
import os
import re
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
# The 270 MB weights: multitask_models/ (scripts/download_large_files.py) or demo/model/ if present,
# otherwise downloaded once from Hugging Face Hub
# (https://huggingface.co/evellee/hs-restricted-goods-distilbert; override with the HF_REPO_ID environment variable).
WEIGHT_DIRS = [HERE.parent / "multitask_models", HERE / "model"]
HF_REPO_ID = os.environ.get("HF_REPO_ID", "evellee/hs-restricted-goods-distilbert")
BLEND_KEY = "p_mtblend_tfidfchar"  # multi-task + linear (TF-IDF + char) blend, the best on validation

HS_CODE_RE = re.compile(
    r"(?i)\b(?:hs|hsn|hts|htsus|tariff|heading|subheading|chapter|code|ode)\b\W{0,3}\d{2,4}(?:[ .]?\d{2,4}){0,3}"
    r"|(?<!\d)\d{4}[ .]\d{2}(?:[ .]\d{2,4}){0,2}(?!\d)"
    r"|(?<!\d)\d{6}(?:\d{2}|\d{4})?(?!\d)"
    r"|(?<![\d.,])\d{4}(?![\d,]|\.\d)"
)
TOKEN_RE = re.compile(r"[a-z0-9]+")

CHAPTER_NAMES = {
    "01": "Live animals", "02": "Meat", "03": "Fish and seafood", "04": "Dairy, eggs, honey", "05": "Other animal products",
    "06": "Live plants, flowers", "07": "Vegetables", "08": "Fruit and nuts", "09": "Coffee, tea, spices", "10": "Cereals",
    "11": "Milling products", "12": "Oil seeds", "13": "Gums, resins", "14": "Plaiting materials", "15": "Fats and oils",
    "16": "Meat and fish preparations", "17": "Sugars", "18": "Cocoa", "19": "Cereal and bakery preparations",
    "20": "Vegetable and fruit preparations", "21": "Misc. food preparations", "22": "Beverages",
    "23": "Food residues, animal feed", "24": "Tobacco", "25": "Salt, stone, cement", "26": "Ores",
    "27": "Mineral fuels and oils", "28": "Inorganic chemicals", "29": "Organic chemicals", "30": "Pharmaceuticals",
    "31": "Fertilisers", "32": "Dyes, paints, inks", "33": "Essential oils, cosmetics", "34": "Soaps, waxes",
    "35": "Glues, enzymes", "36": "Explosives, matches", "37": "Photographic goods", "38": "Misc. chemical products",
    "39": "Plastics", "40": "Rubber", "41": "Hides and leather", "42": "Leather goods, bags", "43": "Furskins",
    "44": "Wood", "45": "Cork", "46": "Basketware", "47": "Pulp", "48": "Paper and paperboard", "49": "Printed matter",
    "50": "Silk", "51": "Wool", "52": "Cotton", "53": "Other vegetable fibres", "54": "Man-made filaments",
    "55": "Man-made staple fibres", "56": "Wadding, felt, rope", "57": "Carpets", "58": "Special woven fabrics",
    "59": "Coated, technical textiles", "60": "Knitted fabrics", "61": "Knitted clothing", "62": "Woven clothing",
    "63": "Other textile articles", "64": "Footwear", "65": "Headgear", "66": "Umbrellas",
    "67": "Feathers, artificial flowers", "68": "Stone and cement articles", "69": "Ceramics", "70": "Glass",
    "71": "Jewellery, precious metals", "72": "Iron and steel", "73": "Iron and steel articles", "74": "Copper",
    "75": "Nickel", "76": "Aluminium", "78": "Lead", "79": "Zinc", "80": "Tin", "81": "Other base metals",
    "82": "Tools, cutlery", "83": "Misc. base-metal articles", "84": "Machinery, computers",
    "85": "Electrical machinery, electronics", "86": "Railway", "87": "Vehicles", "88": "Aircraft, spacecraft",
    "89": "Ships, boats", "90": "Optical, measuring, medical instruments", "91": "Clocks, watches",
    "92": "Musical instruments", "93": "Arms, ammunition", "94": "Furniture, lighting", "95": "Toys, games, sports",
    "96": "Misc. manufactured articles", "97": "Works of art",
}

EXAMPLES = {
    "FPGA chip": "Field-programmable gate array (FPGA) chip for industrial controllers",
    "Ball bearings": "Ball bearings, steel, for electric motors",
    "Thermal camera": "Thermal imaging camera for night vision",
    "CNC lathe": "CNC horizontal lathe for metal turning",
    "Battery listing": "Hot sale 18650 lithium battery 3.7V rechargeable li-ion cell for flashlight",
    "Desk lamp": "Desk lamp with LED bulb",
    "Coffee": "Roasted arabica coffee beans in 1kg bags",
}


def strip_codes(text):
    return re.sub(r"\s+", " ", HS_CODE_RE.sub(" ", str(text))).strip()


# ---------------------------------------------------------------- models
class MultiTaskDistilBert(nn.Module):
    def __init__(self, n_chapters, n_headings, name):
        super().__init__()
        # Architecture only: the fine-tuned weights come from multitask_best.pt
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(name))
        hidden = self.encoder.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.chapter_head = nn.Linear(hidden, n_chapters)
        self.heading_head = nn.Linear(hidden, n_headings)
        self.listed_head = nn.Linear(hidden, 1)

    def forward(self, ids, mask):
        h = self.drop(self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        return self.chapter_head(h), self.heading_head(h), self.listed_head(h).squeeze(-1)


def find_weights():
    for d in WEIGHT_DIRS:
        if (d / "multitask_best.pt").exists():
            return d / "multitask_best.pt"
    if HF_REPO_ID:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(HF_REPO_ID, "multitask_best.pt"))
    st.error("Model weights not found. Run scripts/download_large_files.py demo, or set HF_REPO_ID.")
    st.stop()


@st.cache_resource(show_spinner="Loading the Transformer (about 10 seconds)...")
def load_transformer():
    cfg = json.loads((HERE / "model" / "config.json").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = MultiTaskDistilBert(len(cfg["chapters"]), len(cfg["headings"]), cfg["model_name"])
    model.load_state_dict(torch.load(find_weights(), map_location="cpu"))
    model.eval()
    return cfg, tok, model


@st.cache_resource(show_spinner="Loading the linear model...")
def load_linear():
    z = np.load(HERE.parent / "models" / "high_priority_ensemble.npz", allow_pickle=False)
    tokens = z["vocab_tokens"].tolist()
    return {"vocab": {t: i for i, t in enumerate(tokens)}, "tokens": tokens, "alpha": float(z["alpha"][0]),
            "idf": z["idf"], "w_lin": z["w_lin"], "b_lin": float(z["b_lin"][0]),
            "w_sub": z["w_sub"], "b_sub": float(z["b_sub"][0]), "buckets": z["w_sub"].shape[0]}


@st.cache_data
def load_listed_codes():
    hp = pd.read_csv(HERE.parent / "data" / "high_priority.csv", dtype=str, encoding="utf-8-sig")
    hp["hs_code"] = hp["hs_code"].str.replace(r"\D", "", regex=True).str[:6]
    return hp


@torch.inference_mode()
def predict_transformer(texts):
    cfg, tok, model = load_transformer()
    enc = tok(texts, truncation=True, max_length=cfg["max_len"], padding=True, return_tensors="pt")
    c, h, l = model(enc["input_ids"], enc["attention_mask"])
    return torch.softmax(c, -1).numpy(), torch.softmax(h, -1).numpy(), torch.sigmoid(l).numpy()


def predict_linear(text):
    """One-step baseline (course mate's model): returns probability and word-level contributions."""
    m = load_linear()
    words = TOKEN_RE.findall(text[:1500].lower())
    grams = words + [f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
    counts = Counter(m["vocab"][t] for t in grams if t in m["vocab"])
    contrib = {}
    if counts:
        ids = np.fromiter(counts.keys(), dtype=np.int32)
        x = (1.0 + np.log(np.fromiter(counts.values(), dtype=np.float32))) * m["idf"][ids]
        x /= np.linalg.norm(x)
        parts = x * m["w_lin"][ids]
        logit_lin = float(parts.sum()) + m["b_lin"]
        contrib = {m["tokens"][i].replace("_", " "): float(p) for i, p in zip(ids, parts)}
    else:
        logit_lin = m["b_lin"]
    w1000 = TOKEN_RE.findall(text[:1000].lower())
    sub = w1000 + [f"{w1000[i]}_{w1000[i + 1]}" for i in range(len(w1000) - 1)]
    for w in w1000:
        if len(w) >= 3:
            p = f"<{w}>"
            sub += [p[i:i + 4] for i in range(len(p) - 3)]
    sc = Counter(zlib.crc32(t.encode("utf-8")) % m["buckets"] for t in sub)
    if sc:
        sid = np.fromiter(sc.keys(), dtype=np.int32)
        sv = 1.0 + np.log(np.fromiter(sc.values(), dtype=np.float32))
        sv /= np.linalg.norm(sv)
        logit_sub = float(sv @ m["w_sub"][sid]) + m["b_sub"]
    else:
        logit_sub = m["b_sub"]
    z = m["alpha"] * logit_lin + (1 - m["alpha"]) * logit_sub
    return 1 / (1 + np.exp(-np.clip(z, -30, 30))), contrib


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def analyse(texts):
    cfg = load_transformer()[0]
    alpha = cfg["blends"][BLEND_KEY]["alpha"]
    clean = [strip_codes(t) for t in texts]
    ch_p, hd_p, p_mt = predict_transformer(clean)
    out = []
    for i, t in enumerate(clean):
        p_lin, contrib = predict_linear(t)
        p_final = float(1 / (1 + np.exp(-(alpha * logit(p_mt[i]) + (1 - alpha) * logit(p_lin)))))
        ch_top, hd_top = np.argsort(ch_p[i])[::-1][:3], np.argsort(hd_p[i])[::-1][:3]
        out.append({
            "text": t,
            "chapters": [(cfg["chapters"][j], float(ch_p[i, j])) for j in ch_top],
            "headings": [(cfg["headings"][j], float(hd_p[i, j])) for j in hd_top],
            "p_mt": float(p_mt[i]), "p_lin": float(p_lin), "p_final": p_final, "contrib": contrib,
        })
    return out


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Restricted goods checker", layout="wide")
cfg = load_transformer()[0]
load_linear()
listed = load_listed_codes()
listed_headings = set(listed["hs_code"].str[:4])
default_th = cfg["blends"][BLEND_KEY]["threshold"]

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Flag when the final score is at least", 0.05, 0.95, float(round(default_th, 3)), 0.001,
                          format="%.3f", help=f"Chosen on the validation set: {default_th:.3f}. Lower = catch more, more false alarms.")
    st.caption("Lower threshold: more items flagged, fewer restricted goods missed, more inspections.")
    st.divider()
    st.subheader("Test-set results")
    st.markdown(
        "| | Baseline | Final |\n|---|---|---|\n| PR-AUC | 0.632 | **0.744** |\n"
        "| Caught (of 1,103) | 669 | **727** |\n| False alarms | 435 | **293** |\n"
        "| Inspect to find 90% | 8.8% | **4.2%** |")
    st.caption("89,660 test descriptions never seen in training. On 632 expert-coded Alibaba "
               "listings: 67% chapter and 49% exact heading top-1.")

st.title("Restricted goods checker")
st.write("Describe a product. The model predicts its HS chapter and heading, and whether it is on the "
         "**EU Common High Priority list**: 50 dual-use codes restricted for export to Russia.")

tab_one, tab_many = st.tabs(["One product", "Several products"])

with tab_one:
    if "text" not in st.session_state:
        st.session_state.text = EXAMPLES["FPGA chip"]
    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (label, ex) in zip(cols, EXAMPLES.items()):
        col.button(label, width="stretch", on_click=lambda e=ex: st.session_state.update(text=e))
    text = st.text_area("Product description", key="text", height=90)

    if text.strip():
        r = analyse([text])[0]
        flagged = r["p_final"] >= threshold
        if flagged:
            st.error(f"**High priority: inspect.** Final score {r['p_final']:.1%} (threshold {threshold:.1%})")
        else:
            st.success(f"**Not on the list.** Final score {r['p_final']:.1%} (threshold {threshold:.1%})")
        if r["text"] != text.strip():
            st.caption(f"Numbers that look like HS codes were removed before scoring (as in training): *{r['text']}*")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Chapter (2 digits)")
            for code, p in r["chapters"]:
                mark = " · contains listed codes" if code in cfg["hp_chapters"] else ""
                st.write(f"**{code}** {CHAPTER_NAMES.get(code, '')}{mark}")
                st.progress(p, text=f"{p:.1%}")
        with c2:
            st.subheader("Heading (4 digits)")
            for code, p in r["headings"]:
                mark = " · contains listed codes" if code in listed_headings else ""
                st.write(f"**{code}**{mark}")
                st.progress(p, text=f"{p:.1%}")
        with c3:
            st.subheader("How the score is made")
            a = cfg["blends"][BLEND_KEY]["alpha"]
            st.dataframe(pd.DataFrame({
                "Model": ["Transformer (multi-task DistilBERT)", "Linear baseline (TF-IDF + char)",
                          f"Final blend ({a:.0%} / {1 - a:.0%})"],
                "Score": [f"{r['p_mt']:.1%}", f"{r['p_lin']:.1%}", f"{r['p_final']:.1%}"],
            }), hide_index=True, width="stretch")
            st.caption("The blend averages the two models' log-odds; the weight was chosen on validation.")

        top_hd = r["headings"][0][0]
        codes = listed[listed["hs_code"].str[:4] == top_hd]
        if len(codes):
            with st.expander(f"Listed codes under heading {top_hd} ({len(codes)})", expanded=flagged):
                st.dataframe(codes.rename(columns={"tier": "Tier", "hs_code": "HS code", "text": "Description"}),
                             hide_index=True, width="stretch")

        if r["contrib"]:
            with st.expander("Which words moved the linear model"):
                items = sorted(r["contrib"].items(), key=lambda kv: kv[1])
                up = [f"{w} (+{v:.2f})" for w, v in reversed(items) if v > 0][:6]
                down = [f"{w} ({v:.2f})" for w, v in items if v < 0][:6]
                st.write("**Towards listed:** " + (", ".join(up) or "none"))
                st.write("**Away from listed:** " + (", ".join(down) or "none"))
                st.caption("Only the linear model can be read word by word; the Transformer reads the whole sentence.")

with tab_many:
    lines = st.text_area("One product per line", height=180, value="\n".join(list(EXAMPLES.values())[:5]))
    items = [l for l in lines.splitlines() if l.strip()][:200]
    if items and st.button("Check all", type="primary"):
        with st.spinner(f"Scoring {len(items)} products..."):
            res = [r for start in range(0, len(items), 32) for r in analyse(items[start:start + 32])]
        table = pd.DataFrame([{
            "Description": r["text"],
            "Chapter": f"{r['chapters'][0][0]} {CHAPTER_NAMES.get(r['chapters'][0][0], '')}",
            "Heading": r["headings"][0][0],
            "Final score": r["p_final"],
            "Decision": "High priority" if r["p_final"] >= threshold else "Not listed",
            "Baseline score": r["p_lin"],
        } for r in res]).sort_values("Final score", ascending=False)
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Final score": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
            "Baseline score": st.column_config.NumberColumn(format="percent"),
        })
        st.caption("Sorted by score: a customs officer would inspect from the top down.")
