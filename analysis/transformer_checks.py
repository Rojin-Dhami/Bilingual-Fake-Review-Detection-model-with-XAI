"""Reviewer-requested checks for the fine-tuned transformers (manuscript M33).

The fine-tuned checkpoints are not stored in the repository, so run this on the
machine that holds them (a GPU is strongly recommended for the SHAP step):

    python analysis/transformer_checks.py --model models/transformers/mBERT_finetuned --name mBERT
    python analysis/transformer_checks.py --model models/transformers/XLM_RoBERTa_finetuned --name XLM_RoBERTa
    python analysis/transformer_checks.py --compare mBERT XLM_RoBERTa

Per model it writes, under results/reviewer_checks/:
    <name>_metrics.json       accuracy, macro/weighted F1, per-class P/R/F1, confusion matrix,
                              bootstrap 95% CIs, per-language results, results on the test
                              reviews that were NOT seen during the synthetic pre-training stage
    <name>_predictions.csv    one row per test review
    <name>_shap_words.csv     word-level SHAP (sub-word pieces summed back into words)
    <name>_shap_top_words.png 300-dpi figure, with the number of explained reviews in the title

Label convention: 0 = genuine, 1 = fake.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "results" / "reviewer_checks"
LANGS = ["code_mixed", "english", "romanized_nepali"]  # LabelEncoder order used in preprocessing
SEED = 42
MAX_LEN = 128


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", str(text).lower())).strip()


def metric_block(y, p) -> dict:
    if len(y) == 0:
        return {"n": 0}
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "weighted_f1": float(f1_score(y, p, average="weighted")),
        "genuine": {"precision": float(pr[0]), "recall": float(rc[0]), "f1": float(f1[0]), "support": int(sup[0])},
        "fake": {"precision": float(pr[1]), "recall": float(rc[1]), "f1": float(f1[1]), "support": int(sup[1])},
        "confusion_matrix_rows_true_cols_pred": confusion_matrix(y, p, labels=[0, 1]).tolist(),
    }


def bootstrap_ci(y, p, n=2000) -> dict:
    rng = np.random.default_rng(SEED)
    acc, f1 = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        acc.append(accuracy_score(y[i], p[i]))
        f1.append(f1_score(y[i], p[i], average="macro"))
    return {"accuracy_95ci": np.percentile(acc, [2.5, 97.5]).tolist(),
            "macro_f1_95ci": np.percentile(f1, [2.5, 97.5]).tolist()}


def load_test() -> pd.DataFrame:
    test = pd.read_csv(PROC / "real_test.csv")
    seen = set(pd.read_csv(PROC / "syn_train.csv")["review_text"].map(norm))
    test["language_style"] = test["language_enc"].map(dict(enumerate(LANGS)))
    test["seen_in_pretraining"] = test["review_text"].map(norm).isin(seen)
    return test


def aggregate_words(tokens, values) -> list[tuple[str, float]]:
    """Sum sub-word SHAP values into whole words.

    shap's text masker returns each token as the exact slice of the original string,
    so a token that ends a word carries the trailing whitespace. A word is therefore
    every run of tokens up to and including the first one that ends in whitespace.
    This works for WordPiece (mBERT) and SentencePiece (XLM-R) alike."""
    words, buf, total = [], "", 0.0
    for tok, val in zip(tokens, values):
        buf += tok
        total += float(val)
        if tok.endswith((" ", "\n", "\t")):
            if buf.strip():
                words.append((buf.strip(), total))
            buf, total = "", 0.0
    if buf.strip():
        words.append((buf.strip(), total))
    return words


def run_model(model_dir: str, name: str, shap_n: int, min_count: int) -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()

    def predict_proba(texts) -> np.ndarray:
        texts = [str(t) if str(t).strip() else tok.unk_token for t in list(texts)]
        out = []
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], return_tensors="pt", truncation=True,
                      padding=True, max_length=MAX_LEN).to(device)
            with torch.no_grad():
                out.append(torch.softmax(model(**enc).logits, dim=1).cpu().numpy())
        return np.vstack(out)

    test = load_test()
    y = test["label"].to_numpy()
    prob = predict_proba(test["review_text"])
    pred = prob.argmax(axis=1)
    test.assign(prob_fake=prob[:, 1], pred=pred)[
        ["review_text", "label", "language_style", "seen_in_pretraining", "prob_fake", "pred"]
    ].to_csv(OUT / f"{name}_predictions.csv", index=False)

    unseen = ~test["seen_in_pretraining"].to_numpy()
    metrics = {
        "model": name, "max_length": MAX_LEN,
        "test": metric_block(y, pred) | bootstrap_ci(y, pred) | {"roc_auc": float(roc_auc_score(y, prob[:, 1]))},
        "by_language": {l: metric_block(y[test.language_style.to_numpy() == l],
                                        pred[test.language_style.to_numpy() == l]) for l in LANGS},
        "test_reviews_not_seen_in_pretraining": metric_block(y[unseen], pred[unseen]),
    }

    if shap_n > 0:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        # stratified by label x language so every language style is represented
        groups = [g for _, g in test.groupby(["label", "language_style"])]
        per = max(1, shap_n // len(groups))
        sample = pd.concat([g.sample(min(per, len(g)), random_state=SEED) for g in groups])
        explainer = shap.Explainer(predict_proba, shap.maskers.Text(tok), output_names=["genuine", "fake"])
        sv = explainer(sample["review_text"].tolist(), max_evals=500, batch_size=16)

        rows = []
        for i, (_, r) in enumerate(sample.iterrows()):
            for word, val in aggregate_words(list(sv[i].data), sv[i].values[:, 1]):
                rows.append({"word": word.lower().strip(".,!?\"'()"), "shap_fake": val, "language_style": r.language_style,
                             "label": r.label, "review_text": r.review_text})
        words = pd.DataFrame(rows)
        words = words[words["word"].str.len() > 0]
        words.to_csv(OUT / f"{name}_shap_words.csv", index=False)

        def top(df):
            g = df.groupby("word")["shap_fake"].agg(["mean", "count"])
            g = g[g["count"] >= min_count].sort_values("mean")
            return g

        g = top(words)
        metrics["shap"] = {
            "explainer": "shap.Explainer (Partition) with shap.maskers.Text; masked tokens replaced by the tokenizer mask token",
            "explained_reviews": int(len(sample)), "max_evals": 500,
            "aggregation": "sub-word SHAP values summed per whitespace-delimited word, lower-cased",
            "min_word_count": min_count,
            "top_fake_words": g.tail(15)[::-1].reset_index().to_dict("records"),
            "top_genuine_words": g.head(15).reset_index().to_dict("records"),
            "by_language": {l: {"top_fake_words": top(words[words.language_style == l]).tail(10)[::-1].reset_index().to_dict("records"),
                                "top_genuine_words": top(words[words.language_style == l]).head(10).reset_index().to_dict("records")}
                            for l in LANGS},
        }

        show = pd.concat([g.head(15), g.tail(15)])
        fig, ax = plt.subplots(figsize=(7, 8))
        ax.barh(show.index, show["mean"], color=["#4C72B0" if v < 0 else "#C44E52" for v in show["mean"]])
        for yy, (v, c) in enumerate(zip(show["mean"], show["count"])):
            ax.annotate(f"{v:+.3f} (n={c})", (v, yy), xytext=(4 if v >= 0 else -4, 0),
                        textcoords="offset points", va="center", ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.margins(x=0.25)
        ax.set_xlabel("Mean SHAP value towards the fake class")
        ax.set_title(f"{name}: word-level SHAP on {len(sample)} test reviews\n(words occurring at least {min_count} times)")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}_shap_top_words.png", dpi=300)

    (OUT / f"{name}_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "shap"}, indent=2, default=float))


def compare(a: str, b: str) -> None:
    from statsmodels.stats.contingency_tables import mcnemar

    pa, pb = (pd.read_csv(OUT / f"{n}_predictions.csv") for n in (a, b))
    ca, cb = (pa.pred == pa.label).to_numpy(), (pb.pred == pb.label).to_numpy()
    table = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
    res = {"pair": f"{a} vs {b}", "n": int(len(ca)), "contingency_table": table,
           "discordant": [table[0][1], table[1][0]],
           "mcnemar_exact_p": float(mcnemar(table, exact=True).pvalue)}
    (OUT / f"mcnemar_{a}_vs_{b}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="directory of a fine-tuned checkpoint")
    ap.add_argument("--name", help="short name used in output file names")
    ap.add_argument("--shap-n", type=int, default=150, help="number of test reviews to explain (0 to skip SHAP)")
    ap.add_argument("--min-count", type=int, default=3, help="minimum occurrences for a word to be ranked")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="McNemar test between two models already evaluated")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.model and args.name:
        run_model(args.model, args.name, args.shap_n, args.min_count)
    else:
        ap.error("give --model and --name, or --compare A B")
