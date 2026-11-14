"""Checks requested by the InJET reviewers (manuscript M33).

Runs on CPU with the classical models only. From the repository root:

    python analysis/reviewer_checks.py

Writes results/reviewer_checks/summary.json, report.md and confusion_matrices.png.

Label convention used throughout the repository: 0 = genuine, 1 = fake.
"""
from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC
from statsmodels.stats.contingency_tables import mcnemar
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "reviewer_checks"
SEED = 42
LANGS = ["code_mixed", "english", "romanized_nepali"]  # LabelEncoder order
META = [
    "word_count", "char_count", "avg_word_len", "slang_count",
    "exclamation_count", "question_count", "uppercase_ratio",
    "unique_word_ratio", "has_slang", "rating", "language_enc", "length_enc",
]
NEAR_DUP_THRESHOLD = 0.80


def make_models() -> dict:
    """Hyper-parameters are the grid-search winners recorded in notebooks/traditional_ml.ipynb."""
    lr = LogisticRegression(C=10, solver="liblinear", max_iter=1000,
                            class_weight="balanced", random_state=SEED)
    rf = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_split=2,
                                class_weight="balanced", random_state=SEED, n_jobs=-1)
    xgb = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8,
                        eval_metric="logloss", random_state=SEED, n_jobs=4)
    svc = LinearSVC(C=1.0, class_weight="balanced", max_iter=2000, random_state=SEED)
    ens = VotingClassifier([("lr", lr), ("rf", rf), ("xgb", xgb)], voting="soft")
    return {"Logistic_Regression": lr, "Random_Forest": rf, "XGBoost": xgb,
            "LinearSVC": svc, "Ensemble": ens}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).strip()


def scores(y, p) -> dict:
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    return {
        "accuracy": accuracy_score(y, p),
        "macro_f1": f1_score(y, p, average="macro"),
        "weighted_f1": f1_score(y, p, average="weighted"),
        "genuine": {"precision": pr[0], "recall": rc[0], "f1": f1[0], "support": int(sup[0])},
        "fake": {"precision": pr[1], "recall": rc[1], "f1": f1[1], "support": int(sup[1])},
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, p, labels=[0, 1]).tolist(),
    }


def bootstrap_ci(y, p, n=2000) -> dict:
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append(accuracy_score(y[i], p[i]))
        f1.append(f1_score(y[i], p[i], average="macro"))
    return {"accuracy_95ci": np.percentile(acc, [2.5, 97.5]).tolist(),
            "macro_f1_95ci": np.percentile(f1, [2.5, 97.5]).tolist()}


# ───────────────────────── 1. corpus composition ─────────────────────────
def composition(real_full: pd.DataFrame, syn_full: pd.DataFrame) -> dict:
    scraped = set(pd.read_csv(ROOT / "data" / "theultimatefinal.csv")["review_text"].map(norm))
    is_scraped = real_full["review_text"].map(norm).isin(scraped)
    surface = real_full.assign(
        ends_with_punct=real_full["review_text"].str.strip().str[-1].isin(list(".!?")),
        five_star=real_full["rating"].eq(5),
    ).groupby("label")[["ends_with_punct", "five_star", "word_count", "exclamation_count"]].mean()
    return {
        "evaluation_corpus": {
            "n": len(real_full),
            "label_by_language": pd.crosstab(real_full["label"], real_full["language_style"]).to_dict(),
            "label_by_source": {
                "genuine_scraped": int(((real_full.label == 0) & is_scraped).sum()),
                "genuine_not_scraped": int(((real_full.label == 0) & ~is_scraped).sum()),
                "fake_scraped": int(((real_full.label == 1) & is_scraped).sum()),
                "fake_synthetic": int(((real_full.label == 1) & ~is_scraped).sum()),
            },
            "surface_cues_mean_by_label": surface.round(3).to_dict(),
        },
        "pretraining_corpus": {
            "n": len(syn_full),
            "label_by_language": pd.crosstab(syn_full["label"], syn_full["language_style"]).to_dict(),
            "label_by_domain": pd.crosstab(syn_full["label"], syn_full["domain"]).to_dict(),
        },
    }


# ───────────────────────── 2. duplicates / leakage ─────────────────────────
def near_dup_mask(test_texts, train_texts) -> np.ndarray:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    a = vec.fit_transform(pd.concat([train_texts, test_texts]).map(norm))
    tr, te = a[: len(train_texts)], a[len(train_texts):]
    return cosine_similarity(te, tr, dense_output=False).max(axis=1).toarray().ravel() >= NEAR_DUP_THRESHOLD


def leakage(rt, rv, rte, st) -> tuple[dict, np.ndarray]:
    tr, va, te = (set(d["review_text"].map(norm)) for d in (rt, rv, rte))
    syn_train = set(st["review_text"].map(norm))
    te_norm = rte["review_text"].map(norm)
    nd = near_dup_mask(rte["review_text"], rt["review_text"])
    in_pre = te_norm.isin(syn_train).to_numpy()
    out = {
        "exact_duplicates_test_in_train": len(te & tr),
        "exact_duplicates_test_in_val": len(te & va),
        "exact_duplicates_val_in_train": len(va & tr),
        "near_duplicate_threshold_char_tfidf_cosine": NEAR_DUP_THRESHOLD,
        "near_duplicates_test_in_train": {
            "total": int(nd.sum()), "of": len(rte),
            "genuine": int(nd[rte.label.to_numpy() == 0].sum()),
            "fake": int(nd[rte.label.to_numpy() == 1].sum()),
        },
        "test_reviews_also_in_pretraining_train_split": {
            "total": int(in_pre.sum()), "of": len(rte),
            "genuine": int(in_pre[rte.label.to_numpy() == 0].sum()),
            "fake": int(in_pre[rte.label.to_numpy() == 1].sum()),
            "fake_share_of_test_fakes": float(in_pre[rte.label.to_numpy() == 1].mean()),
        },
    }
    return out, (nd | in_pre)


# ───────────────────────── 3. fixed-split results + ablation ─────────────────────────
def fixed_split(rt, rte, contaminated) -> tuple[dict, dict]:
    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2)).fit(rt["review_text"])
    feats = {
        "tfidf+metadata": lambda d: hstack([tfidf.transform(d["review_text"]),
                                            csr_matrix(d[META].values.astype(float))]).tocsr(),
        "tfidf_only": lambda d: tfidf.transform(d["review_text"]),
        "metadata_only": lambda d: csr_matrix(d[META].values.astype(float)),
    }
    y_tr, y_te = rt["label"].to_numpy(), rte["label"].to_numpy()
    lang = rte["language_enc"].to_numpy()
    res, preds = {}, {}
    for fname, build in feats.items():
        res[fname] = {}
        for mname, model in make_models().items():
            p = model.fit(build(rt), y_tr).predict(build(rte))
            r = scores(y_te, p) | bootstrap_ci(y_te, p)
            r["by_language"] = {
                LANGS[k]: {"n": int((lang == k).sum()),
                           "accuracy": accuracy_score(y_te[lang == k], p[lang == k]),
                           "macro_f1": f1_score(y_te[lang == k], p[lang == k], average="macro")}
                for k in range(3)
            }
            clean = ~contaminated
            r["after_removing_leaked_or_near_duplicate_test_items"] = {
                "n": int(clean.sum()),
                "accuracy": accuracy_score(y_te[clean], p[clean]),
                "macro_f1": f1_score(y_te[clean], p[clean], average="macro"),
            }
            res[fname][mname] = r
            preds[(fname, mname)] = p
    return res, preds


def mcnemar_tests(preds, y) -> dict:
    out = {}
    names = [m for (f, m) in preds if f == "tfidf+metadata"]
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ca, cb = preds[("tfidf+metadata", a)] == y, preds[("tfidf+metadata", b)] == y
            table = [[int((ca & cb).sum()), int((ca & ~cb).sum())],
                     [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
            out[f"{a} vs {b}"] = {"discordant": [table[0][1], table[1][0]],
                                  "p_value_exact": float(mcnemar(table, exact=True).pvalue)}
    return out


# ───────────────────────── 4. repeated 5-fold CV, nothing fitted outside the fold ──────
def cross_validation(real_full: pd.DataFrame) -> dict:
    num = ["word_count", "char_count", "avg_word_len", "slang_count", "exclamation_count",
           "question_count", "uppercase_ratio", "unique_word_ratio", "has_slang", "rating"]
    cat = ["language_style", "length_type"]
    text = ("tfidf", TfidfVectorizer(max_features=8000, ngram_range=(1, 2)), "review_text")
    meta = [("num", StandardScaler(), num), ("cat", OrdinalEncoder(), cat)]
    sets = {"tfidf+metadata": [text] + meta, "tfidf_only": [text], "metadata_only": meta}
    X, y = real_full, real_full["label"].to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    strat = real_full["label"].astype(str) + "_" + real_full["language_style"]
    out = {}
    for fname, cols in sets.items():
        out[fname] = {}
        for mname, model in make_models().items():
            acc, f1 = [], []
            for tr, te in cv.split(X, strat):
                pipe = Pipeline([("f", ColumnTransformer(cols)), ("m", model)])
                p = pipe.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
                acc.append(accuracy_score(y[te], p))
                f1.append(f1_score(y[te], p, average="macro"))
            out[fname][mname] = {"accuracy_mean": float(np.mean(acc)), "accuracy_std": float(np.std(acc)),
                                 "macro_f1_mean": float(np.mean(f1)), "macro_f1_std": float(np.std(f1))}
    return out


# ───────────────────────── 5. does the model detect "fake" or "synthetic"? ───────────
def source_probe(rt, syn_full) -> dict:
    """Train on the evaluation corpus (text only), then score reviews that are labelled
    GENUINE in the pre-training corpus. Those reviews come from the generated source
    files (data/G_review*.csv), not from the scraped file. A detector of deceptive
    content should call them genuine; a detector of text source will call them fake."""
    seen = set(rt["review_text"].map(norm))
    gen = syn_full[(syn_full.label == 0) & ~syn_full["review_text"].map(norm).isin(seen)]
    pipe = Pipeline([("t", TfidfVectorizer(max_features=8000, ngram_range=(1, 2))),
                     ("m", LogisticRegression(C=10, solver="liblinear", max_iter=1000,
                                              class_weight="balanced", random_state=SEED))])
    pipe.fit(rt["review_text"], rt["label"])
    p = pipe.predict(gen["review_text"])
    by_lang = gen.assign(pred_fake=p).groupby("language_style")["pred_fake"].mean()
    return {"n_generated_genuine_reviews": len(gen),
            "share_predicted_fake": float(p.mean()),
            "share_predicted_fake_by_language": by_lang.round(4).to_dict()}


# ───────────────────────── report ─────────────────────────
def pct(x):
    return f"{100 * x:.2f}"


def write_report(s: dict) -> None:
    comp, leak = s["composition"]["evaluation_corpus"], s["leakage"]
    L = ["# Reviewer-requested checks (M33)", "",
         "Generated by `analysis/reviewer_checks.py`. Label 0 = genuine, 1 = fake. "
         "Classical models only; transformer and BiLSTM checkpoints are not in the repository.", "",
         "## 1. Composition of the evaluation corpus (`data/processed/processed_real_reviews.csv`)", "",
         f"- {comp['n']} reviews after exact-duplicate removal.",
         f"- Label by source: {comp['label_by_source']}",
         "- Label by language style:", "",
         "| Language style | Genuine | Fake |", "|---|---|---|"]
    for lang, d in comp["label_by_language"].items():
        L.append(f"| {lang} | {d[0]} | {d[1]} |")
    sc = comp["surface_cues_mean_by_label"]
    L += ["", "- Surface cues, mean by label (0 / 1): "
          + "; ".join(f"{k}: {v[0]} / {v[1]}" for k, v in sc.items()), "",
          "## 2. Duplicates and leakage", "",
          f"- Exact duplicates test∩train: {leak['exact_duplicates_test_in_train']}, "
          f"test∩val: {leak['exact_duplicates_test_in_val']}, val∩train: {leak['exact_duplicates_val_in_train']}.",
          f"- Near duplicates (char 3–5-gram TF-IDF cosine ≥ {NEAR_DUP_THRESHOLD}) of a training review in the test split: "
          f"{leak['near_duplicates_test_in_train']}",
          f"- Test reviews that also occur in the pre-training training split (`syn_train.csv`): "
          f"{leak['test_reviews_also_in_pretraining_train_split']}", "",
          "## 3. Fixed 60/20/20 split, test set (n = 378), TF-IDF + metadata", "",
          "| Model | Acc. | Macro-F1 | Acc. 95% CI | Genuine P/R/F1 | Fake P/R/F1 | Confusion [[TN, FP], [FN, TP]] |",
          "|---|---|---|---|---|---|---|"]
    for m, r in s["fixed_split"]["tfidf+metadata"].items():
        g, f, ci = r["genuine"], r["fake"], r["accuracy_95ci"]
        L.append(f"| {m} | {pct(r['accuracy'])} | {pct(r['macro_f1'])} | {pct(ci[0])}–{pct(ci[1])} | "
                 f"{g['precision']:.3f}/{g['recall']:.3f}/{g['f1']:.3f} | "
                 f"{f['precision']:.3f}/{f['recall']:.3f}/{f['f1']:.3f} | {r['confusion_matrix_rows_true_cols_pred']} |")
    L += ["", "## 4. Feature ablation (test accuracy %, fixed split)", "",
          "| Model | TF-IDF + metadata | TF-IDF only | Metadata only |", "|---|---|---|---|"]
    fs = s["fixed_split"]
    for m in fs["tfidf+metadata"]:
        L.append(f"| {m} | " + " | ".join(pct(fs[k][m]["accuracy"]) for k in
                                           ("tfidf+metadata", "tfidf_only", "metadata_only")) + " |")
    L += ["", "## 5. Accuracy % by language style (TF-IDF + metadata, fixed split)", "",
          "| Model | " + " | ".join(f"{l} (n={fs['tfidf+metadata']['Ensemble']['by_language'][l]['n']})" for l in LANGS) + " |",
          "|---|---|---|---|"]
    for m, r in fs["tfidf+metadata"].items():
        L.append(f"| {m} | " + " | ".join(pct(r["by_language"][l]["accuracy"]) for l in LANGS) + " |")
    L += ["", "## 6. Repeated stratified 5-fold CV (3 repeats; TF-IDF, scaler and encoders fitted inside each fold)", "",
          "| Model | TF-IDF + metadata | TF-IDF only | Metadata only |", "|---|---|---|---|"]
    cv = s["cross_validation"]
    for m in cv["tfidf+metadata"]:
        L.append(f"| {m} | " + " | ".join(
            f"{pct(cv[k][m]['accuracy_mean'])} ± {pct(cv[k][m]['accuracy_std'])}"
            for k in ("tfidf+metadata", "tfidf_only", "metadata_only")) + " |")
    L += ["", "## 7. Accuracy after removing leaked / near-duplicate test items (TF-IDF + metadata)", "",
          "| Model | n | Accuracy % | Macro-F1 % |", "|---|---|---|---|"]
    for m, r in fs["tfidf+metadata"].items():
        c = r["after_removing_leaked_or_near_duplicate_test_items"]
        L.append(f"| {m} | {c['n']} | {pct(c['accuracy'])} | {pct(c['macro_f1'])} |")
    L += ["", "## 8. McNemar exact tests between classical models (TF-IDF + metadata, test set)", "",
          "| Pair | Discordant (A right/B wrong, A wrong/B right) | p |", "|---|---|---|"]
    for k, v in s["mcnemar"].items():
        L.append(f"| {k} | {v['discordant'][0]}, {v['discordant'][1]} | {v['p_value_exact']:.3f} |")
    sp = s["source_probe"]
    L += ["", "## 9. Source probe", "",
          f"A text-only logistic regression trained on the evaluation training split was applied to "
          f"{sp['n_generated_genuine_reviews']} reviews labelled genuine in the pre-training corpus "
          f"(from `data/G_review*.csv`, not from the scraped file). "
          f"It labels {pct(sp['share_predicted_fake'])}% of them fake "
          f"(by language style: {sp['share_predicted_fake_by_language']}).", ""]
    (OUT / "report.md").write_text("\n".join(L), encoding="utf-8")


def plot_cms(fixed: dict) -> None:
    res = fixed["tfidf+metadata"]
    fig, axes = plt.subplots(1, len(res), figsize=(3.2 * len(res), 3.4))
    for ax, (m, r) in zip(axes, res.items()):
        cm = np.array(r["confusion_matrix_rows_true_cols_pred"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["genuine", "fake"])
        ax.set_yticks([0, 1], ["genuine", "fake"])
        ax.set_xlabel("Predicted")
        ax.set_title(m.replace("_", " "), fontsize=10)
    axes[0].set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=300)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rt, rv, rte = (pd.read_csv(PROC / f"real_{s}.csv") for s in ("train", "val", "test"))
    st = pd.read_csv(PROC / "syn_train.csv")
    real_full = pd.read_csv(PROC / "processed_real_reviews.csv")
    syn_full = pd.read_csv(PROC / "processed_reviews.csv")

    summary = {"composition": composition(real_full, syn_full)}
    summary["leakage"], contaminated = leakage(rt, rv, rte, st)
    summary["fixed_split"], preds = fixed_split(rt, rte, contaminated)
    summary["mcnemar"] = mcnemar_tests(preds, rte["label"].to_numpy())
    summary["cross_validation"] = cross_validation(real_full)
    summary["source_probe"] = source_probe(rt, syn_full)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    write_report(summary)
    plot_cms(summary["fixed_split"])
    print((OUT / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
