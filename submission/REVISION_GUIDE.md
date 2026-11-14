# M33 revision guide — camera-ready for InJET Vol. 4(1)

Paper: *Bilingual Fake Review Detection: A Multilingual Approach for English, Romanized Nepali, and Code-Mixed Text with Explainable AI*
Due: 16 November 2026 (camera-ready paper, authors' response form, signed self-declaration form).

The manuscript file was not available when this guide was written (it is not in the repository and was not attached to the journal's email). Everything below is therefore based on the reviewers' comments, the code, the data and the saved results in this repository. Section numbers refer to the numbering the reviewers quote.

Items marked **[AUTHORS]** need information only you have.

---

## 1. Read this first: the manuscript and the repository describe different studies

The reviewers' comments show that the manuscript describes a manually annotated, real-world dataset evaluated with 5-fold cross-validation. The repository that produced the reported numbers (99.21 % accuracy and ROC-AUC 0.9990 are exactly the mBERT fine-tuned result in `results/metrics/transformer_results.json`) does something different:

| The manuscript says (per the reviewers) | What the code and data show |
|---|---|
| Reviews were manually labelled fake/genuine using criteria such as excessive sentiment, generic praise and implausible reviewer profiles | No annotation step exists. In the evaluation corpus all 955 genuine reviews are the scraped reviews (`data/theultimatefinal.csv`, all assigned label 0 in `notebooks/preprocessing.ipynb`, cell 34) and all 933 fake reviews are generated text sampled from `data/data.json` and `data/synthetic_fake_reviews.csv` (cell 15). Label and text source coincide exactly. |
| About 6,000 real reviews (2,700 / 3,300) from several platforms | 960 scraped reviews. The remaining ~5,500 texts (both classes of the 4,474-review pre-training corpus, and every fake review) are generated. |
| Results are 5-fold cross-validation | Results are from one fixed, stratified 60/20/20 split (1,132 / 378 / 378), single run, seed 42. Five-fold CV is used only inside the grid search on the synthetic training split. |
| Per-language TF-IDF; a sentiment-polarity feature | One TF-IDF (1–2-grams, 8,000 features) fitted on the training split. No sentiment feature is computed anywhere. |
| Deep models are text-only, which explains their weaker results | The BiLSTM models concatenate the same metadata vector before the classifier (`notebooks/deep_nn.ipynb`). Only the transformers are text-only. |
| Global SHAP over all evaluation samples | SHAP was run on 10 sentences written by the authors for the purpose (`notebooks/xai.ipynb`, cell 5), not on test reviews. |
| Text is lower-cased | True for TF-IDF and the BiLSTM models. The transformers use cased tokenizers on the original text. |

Three checks run for this revision (`analysis/reviewer_checks.py`, output in `results/reviewer_checks/`) explain the 99 % accuracy both reviewers questioned:

1. **The task is separable by text source.** 88.6 % of fake reviews end with `.`, `!` or `?` against 21.4 % of genuine ones; fake reviews average 27.9 words against 11.6; 67 % of genuine reviews are 5-star against 38 % of fake ones. Metadata alone reaches 87–92 % accuracy. The star ratings and dates of part of the synthetic fakes are themselves random draws conditioned on the fake type (`src/pre.py`, `generate_rating`, `generate_date`).
2. **The classifier detects generated text, not deception.** A text-only logistic regression trained on the evaluation training split labels 68.1 % of the 2,184 *generated genuine-style* reviews as fake.
3. **Pre-training leakage for the two-stage models.** 137 of the 187 fake reviews in the test split (73.3 %) also occur in `syn_train.csv`, the split used to pre-train the transformers and BiLSTM models before fine-tuning. The classical models are refitted from scratch and are not affected. There are also 6 test reviews identical to a training review after case and punctuation normalisation, and 16 near-duplicates.

So the honest answer to "is 99.21 % too high?" is yes: it measures how well the models separate scraped reviews from generated ones, with most test fakes already seen in pre-training.

### What this means for the submission

The annotation details Reviewer 1 and Reviewer 2 ask for (number of annotators, guidelines, kappa, disagreement resolution) cannot be supplied from this project, because no annotation was done. They must not be invented. Two courses are open:

- **A. Correct the paper to describe what was done (the text in sections 2–4 below).** The contribution becomes: a bilingual review corpus of scraped genuine reviews plus generated fake reviews, a two-stage training pipeline, a ten-model comparison, and an explicit analysis of the source artefacts and their effect. The headline claims are softened accordingly. This is a material change to an accepted paper, so tell the editor about it in the cover email rather than only in the response form; the editor may want the reviewers to look again.
- **B. If a manual annotation really was carried out outside this repository**, add that labelled data and the annotation records to the project, re-run the experiments on it, and report the true agreement statistics. In that case the numbers in the paper will change and most of sections 2–4 below need rewriting.

Everything else in this guide follows course A, since that is what the repository supports.

**[AUTHORS]** Before signing the self-declaration form (which affirms data integrity), make sure the camera-ready text matches the table above.

---

## 2. Changes by manuscript section

### Title
The title can stay. Consider "with SHAP-based Explanation" in place of "with Explainable AI" only if the editor permits a title change; otherwise leave it.

### Abstract (single paragraph, as Reviewer 1 requests)

> Fake reviews undermine trust in online platforms, and little work addresses them for Nepali users, who commonly write in English, Romanized Nepali and code-mixed text. This paper presents a bilingual fake review detection pipeline and an analysis of what its models learn. Because no labelled fake reviews exist for this setting, the evaluation corpus pairs 955 reviews collected from **[AUTHORS: platform(s)]**, treated as genuine, with 933 synthetically generated fake reviews across the three language styles; a further 4,474 generated reviews are used for a first training stage. Ten models are compared on a fixed stratified test split of 378 reviews: logistic regression, linear SVM, random forest, XGBoost and a soft-voting ensemble on TF-IDF and metadata features; BiLSTM, BiLSTM with attention and CNN-BiLSTM; and fine-tuned mBERT and XLM-RoBERTa. mBERT obtains the highest accuracy (99.21 %), followed by XLM-RoBERTa (98.68 %) and random forest (97.62 %). Additional checks show that these figures largely reflect differences between collected and generated text rather than deceptive intent: metadata features alone reach 87–92 % accuracy, a text-only classifier labels 68 % of generated genuine-style reviews as fake, and 73 % of the fake test reviews were also present in the first-stage training data of the neural models. SHAP is used to illustrate token-level attributions for mBERT. The results should therefore be read as an upper bound obtained on partly synthetic data, and the paper identifies manual annotation of real fake reviews as the necessary next step.

Check the XLM-RoBERTa and random-forest figures against your tables; they are the values in `results/metrics/`.

### Keywords (five, as Reviewer 1 requests)
Fake review detection; Code-mixed text; Romanized Nepali; Multilingual transformers; Explainable AI

### 1. Introduction
- Contributions list: say **ten** models (5 classical + 3 recurrent + 2 transformers), not nine. Same correction in the Conclusion.
- Replace "state-of-the-art" with "the highest accuracy among the compared models". No prior method is evaluated on this corpus.
- Replace "manually annotated real-world dataset" with "a corpus of collected genuine reviews and synthetically generated fake reviews".
- Add one sentence at the end of the contributions: "We also quantify how much of the measured accuracy is attributable to differences between collected and generated text."

### 2. Literature review (Reviewer 2, minor 5)
Add a short paragraph. References to add are in section 5 of this guide.

> Standard benchmarks for fake review detection are English-only: the gold-standard deceptive opinion spam corpus of Ott et al. and the YelpChi, YelpNYC and YelpZip datasets built from Yelp's filter labels (Mukherjee et al.; Rayana and Akoglu). For code-mixed and Indic text, SemEval-2020 Task 9 (SentiMix) established benchmarks for Hindi–English and Spanish–English sentiment analysis, and language-specific encoders such as MuRIL, IndicBERT and NepBERTa have been shown to outperform general multilingual models on Indian languages and Devanagari Nepali. None of these resources covers Romanized Nepali or Nepali–English code-mixed reviews, and no labelled fake review corpus exists for them, which motivates the corpus construction in Section 3.

### 3. Dataset (merge 3.1 and 3.2, as Reviewer 1 requests)

Replace the dataset section with the following. Use exact numbers everywhere and remove "approximately 6,000", "2,700 / 3,300" and any platform list that does not match where the 960 reviews were collected.

> **3.1 Corpus construction.** The study uses two corpora. The *evaluation corpus* contains 960 customer reviews collected from **[AUTHORS: platform(s), e.g. public product pages of …, collection period, tool used]**, and 960 fake reviews drawn at random (seed 42) from a pool of 2,374 synthetically generated fake reviews, restricted to reviews longer than ten words. The collected reviews were not individually verified and are treated as genuine; this is an assumption, and some of them may in fact be promotional or inauthentic. The generated fake reviews were produced with **[AUTHORS: generation method, e.g. the LLM and prompts used, or templates]** to imitate four patterns: generic bot-like text, positive spam, negative attacks and neutral filler. After removing exact duplicate texts, the evaluation corpus has 1,888 reviews (955 genuine, 933 fake).
>
> The *first-stage corpus* is entirely synthetic. It contains 4,474 generated reviews (2,184 written in a genuine style, 2,290 in a fake style) across five domains (food, hotel and restaurant, product, services, transportation), and is used only to initialise the neural models before fine-tuning. The fake reviews in the evaluation corpus were sampled from the same pool as the fake reviews of this corpus (see Section 4.6).
>
> **3.2 Language styles.** Each review carries one of three language-style labels: English, Romanized Nepali or code-mixed. **[AUTHORS: state how the label was assigned for the collected reviews — manually by which author, or by which rule.]** Table X gives the distribution.

Table X (evaluation corpus, after de-duplication):

| Language style | Genuine (collected) | Fake (generated) | Total |
|---|---|---|---|
| English | 339 | 262 | 601 |
| Romanized Nepali | 257 | 227 | 484 |
| Code-mixed | 359 | 444 | 803 |
| Total | 955 | 933 | 1,888 |

First-stage corpus: English 641 / 737, Romanized Nepali 590 / 587, code-mixed 953 / 966 (genuine-style / fake-style).

> **3.3 Operational definition of the fake class.** In this paper a *fake* review is a generated review written to imitate one of the four patterns above, for example "yo scooter ekdam ramro, mileage babbal, best scooter in the world!!!" (positive spam) or "yo cafe ko khana bekar, cook lai kehi aaudaina, go somewhere else!!!" (negative attack). A *genuine* review is a collected review, for example "Use garna baki chha, smell ni thikai chha average lagyo, ramro sanga aipugeko thiyo". The labels therefore encode the origin of the text. No human annotation of deceptiveness was performed, so no inter-annotator agreement can be reported.
>
> **3.4 Metadata.** Collected reviews retain their star rating and date. For the generated fake reviews that had no rating, a rating was sampled from a distribution conditioned on the fake pattern (for example, 70 % five-star for positive spam, 60 % one-star for negative attacks) and a date was sampled uniformly from 2022–2025. Rating is consequently partly simulated for the fake class and is correlated with the label by construction. Slang is detected by matching against a hand-compiled list of 51 English, Romanized Nepali and code-mixed slang terms (`src/pre.py`); no sentiment-polarity tool is used.

Delete the sentences about "implausible reviewer profiles", about star rating being used as a labelling cue, and about a sentiment-polarity tool. If Table 1 lists an 80/20 split or 5-fold CV, replace with the protocol in 4.5 below. Make the platform list identical in the Abstract, Section 3 and Table 1.

### 4. Methodology

**4.1 Preprocessing.** State: exact duplicate texts removed before splitting; TF-IDF lower-cases the text; the BiLSTM models lower-case and split on whitespace; the transformer models receive the original cased text through their own sub-word tokenizers (`bert-base-multilingual-cased`, `xlm-roberta-base`) with a maximum length of 128 tokens. Remove the statement that all text is lower-cased, and remove "per-language TF-IDF". (This also answers Reviewer 2's question about assigning a language to an unseen review: a single TF-IDF is used, so none is needed. The language-style label is, however, one of the metadata features, so at inference time it has to be supplied or predicted; say so.)

**4.2 Features for classical models.** TF-IDF, unigrams and bigrams, 8,000 features, fitted on the training split only, concatenated with 12 metadata features: word count, character count, average word length, slang count, slang flag, exclamation count, question-mark count, upper-case ratio, unique-word ratio, star rating, language style and length bucket. The standard scaler and label encoders are fitted on the training split only.

**4.3 Model configurations** (add as a table).

| Model | Configuration |
|---|---|
| Logistic regression | C = 10, liblinear, balanced class weights. Grid: C ∈ {0.01, 0.1, 1, 10}; solver ∈ {liblinear, lbfgs} |
| Random forest | 300 trees, no depth limit, min_samples_split = 2, balanced class weights. Grid: trees ∈ {100, 200, 300}; depth ∈ {5, 10, none}; min_samples_split ∈ {2, 5} |
| XGBoost | 200 trees, depth 6, learning rate 0.1, subsample 0.8. Grid: trees ∈ {100, 200}; depth ∈ {4, 6, 8}; learning rate ∈ {0.01, 0.1}; subsample ∈ {0.8, 1.0} |
| Linear SVM | C = 1, balanced class weights, not tuned |
| Ensemble | Soft voting over the tuned logistic regression, random forest and XGBoost |
| BiLSTM | Trainable embedding (128-d, random initialisation, 10,000-word vocabulary), 2-layer bidirectional LSTM (hidden 128), dropout 0.3, final hidden state concatenated with metadata, linear classifier. Sequence length 100 |
| BiLSTM + attention | As above with additive attention pooling over the LSTM outputs |
| CNN-BiLSTM | Embedding, 1-D convolution (128 filters, kernel 3), bidirectional LSTM (hidden 128), dropout 0.3 |
| Recurrent models, training | Adam, weight decay 1e-5, gradient clipping 1.0, batch 32, ReduceLROnPlateau (factor 0.5, patience 2). Stage 1: learning rate 1e-3, up to 20 epochs, early stopping on validation loss with patience 5. Stage 2: learning rate 1e-4, up to 5 epochs, patience 3; embedding and classifier layers re-initialised because the vocabulary is rebuilt. Unweighted cross-entropy |
| mBERT, XLM-RoBERTa | Text only, maximum length 128. Stage 1: 10 epochs, learning rate 3e-5, batch 16. Stage 2: 5 epochs, learning rate 2e-5, batch 8. Weight decay 0.01, warm-up ratio 0.1, mixed precision. No early stopping; the final-epoch model is evaluated |

Grid search used 5-fold cross-validation on the first-stage training split with weighted F1 as the criterion; the test splits were never used for tuning.

**4.4 Reproducibility.** All splits and classical models use random seed 42. Each model was trained once; no seed was fixed for the neural models. Experiments ran on **[AUTHORS: GPU model and memory, CPU, RAM]** under Windows with Python **[AUTHORS: version]**, PyTorch 2.6.0 (CUDA 12.4), Transformers 5.3.0, scikit-learn 1.8.0, XGBoost 3.2.0 and SHAP 0.51.0.

**4.5 Evaluation protocol** (replaces the current text; this resolves Reviewer 2, major 2 and 4).

> Both corpora are split once with stratification on label and language style: 80/10/10 for the first-stage corpus (3,579 / 447 / 448) and 60/20/20 for the evaluation corpus (1,132 / 378 / 378). Neural models are trained on the first-stage training split and then fine-tuned on the evaluation training split; classical models are refitted on the evaluation training split with the hyper-parameters selected in the first stage. All reported results are on the 378-review evaluation test split (191 genuine, 187 fake). Precision, recall and F1 are weighted averages over the two classes; because the classes are almost balanced, weighted recall equals accuracy and macro and weighted F1 differ by less than 0.001. Per-class figures are given in Table Y. Five-fold cross-validation is used only for hyper-parameter selection, and separately as a stability check for the classical models (Table Z).

Change "macro F1" in Section 4.5 to "weighted F1" (or recompute macro F1; the values are effectively the same).

**4.6 Limitations of the evaluation design** (new subsection; put it here or at the start of the Discussion).

> Three properties of the corpus affect how the results should be read. First, the label coincides with the origin of the text: every genuine review was collected and every fake review was generated. Surface properties differ sharply between the two (88.6 % of fake reviews end with terminal punctuation against 21.4 % of genuine reviews; mean length 27.9 against 11.6 words), and the 12 metadata features alone give 86.8–92.6 % test accuracy. Second, a text-only logistic regression trained on the evaluation corpus labels 68.1 % of the 2,184 generated genuine-style reviews of the first-stage corpus as fake, which indicates that the models respond to generated text in general rather than to deceptive content. Third, 137 of the 187 fake reviews in the test split (73.3 %) also occur in the first-stage training split, so the two-stage neural models saw them, with their labels, before fine-tuning; the classical models are not affected. Six test reviews are identical to a training review after case and punctuation normalisation and a further ten are near-duplicates (character n-gram cosine similarity of at least 0.8). The reported accuracies are therefore optimistic and should not be taken as estimates of performance on real fake reviews.

### 5. Results

Keep the existing ten-model table (it matches `results/metrics/`), label the averaging as weighted, and add the following. All values are produced by `analysis/reviewer_checks.py`; the script retrains the classical models, so the random forest (98.15 %) and ensemble (97.88 %) differ slightly from the originally saved runs (97.62 %, 97.35 %). Use one set consistently; the re-run is recommended because it comes with per-class figures and intervals.

**Table Y. Classical models on the test split (n = 378), TF-IDF + metadata.**

| Model | Accuracy % (95 % CI) | Genuine P / R / F1 | Fake P / R / F1 | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| Logistic regression | 96.30 (94.18–98.15) | 0.989 / 0.937 / 0.962 | 0.939 / 0.989 / 0.964 | 179 | 12 | 2 | 185 |
| Random forest | 98.15 (96.83–99.21) | 1.000 / 0.963 / 0.981 | 0.964 / 1.000 / 0.982 | 184 | 7 | 0 | 187 |
| XGBoost | 97.35 (95.77–98.94) | 0.974 / 0.974 / 0.974 | 0.973 / 0.973 / 0.973 | 186 | 5 | 5 | 182 |
| Linear SVM | 97.88 (96.30–99.21) | 0.989 / 0.969 / 0.979 | 0.969 / 0.989 / 0.979 | 185 | 6 | 2 | 185 |
| Ensemble | 97.88 (96.30–99.21) | 0.995 / 0.963 / 0.979 | 0.964 / 0.995 / 0.979 | 184 | 7 | 1 | 186 |

Confidence intervals are percentile bootstrap intervals (2,000 resamples). Figure: `results/reviewer_checks/confusion_matrices.png` (300 dpi).

**Table Z. Feature ablation and stability (accuracy %).** Cross-validation is repeated stratified 5-fold (3 repeats) on the 1,888-review evaluation corpus with the vectoriser, scaler and encoders fitted inside each fold; values are mean ± standard deviation over 15 folds.

| Model | Test: TF-IDF + metadata | Test: TF-IDF only | Test: metadata only | CV: TF-IDF + metadata | CV: TF-IDF only | CV: metadata only |
|---|---|---|---|---|---|---|
| Logistic regression | 96.30 | 97.35 | 86.77 | 96.96 ± 1.20 | 96.75 ± 0.98 | 87.48 ± 0.75 |
| Random forest | 98.15 | 96.83 | 92.06 | 97.95 ± 0.49 | 95.73 ± 0.89 | 91.77 ± 0.91 |
| XGBoost | 97.35 | 91.80 | 92.33 | 96.50 ± 0.91 | 92.81 ± 0.92 | 91.77 ± 1.03 |
| Linear SVM | 97.88 | 97.62 | 88.62 | 97.58 ± 1.17 | 96.98 ± 1.05 | 87.75 ± 1.03 |
| Ensemble | 97.88 | 97.09 | 92.59 | 97.49 ± 0.83 | 95.97 ± 0.74 | 91.97 ± 0.82 |

Text to accompany it:

> Removing the metadata changes the linear models by about one point or less and lowers the tree-based models by 1.3–5.6 points, so the comparison between the classical models (text and metadata) and the transformers (text only) is not materially distorted by the metadata. The recurrent models also receive the metadata vector. Metadata alone gives 87–92 %, which reflects the construction of the corpus (Section 4.6).

**Table W. Accuracy % by language style, classical models (test split).**

| Model | English (n = 121) | Romanized Nepali (n = 96) | Code-mixed (n = 161) |
|---|---|---|---|
| Logistic regression | 95.87 | 98.96 | 95.03 |
| Random forest | 96.69 | 100.00 | 98.14 |
| XGBoost | 97.52 | 98.96 | 96.27 |
| Linear SVM | 96.69 | 100.00 | 97.52 |
| Ensemble | 97.52 | 100.00 | 96.89 |

A platform or domain breakdown is not possible for the evaluation corpus: the collected reviews carry no domain field. Say so in one sentence.

**Statistical comparison.** Between the classical models, exact McNemar tests on the test split give p ≥ 0.065 for every pair except logistic regression against the ensemble (p = 0.031, not significant after correction for ten comparisons). For mBERT against XLM-RoBERTa the difference is two test reviews out of 378 (375 against 373 correct). **[AUTHORS: run `python analysis/transformer_checks.py --compare mBERT XLM_RoBERTa` after evaluating both models to get the exact p-value; it cannot be below 0.5 with a two-review difference.]** Replace "statistically meaningful" with: "The difference between mBERT and XLM-RoBERTa (two test reviews) is not statistically significant."

**Transformer per-class and per-language results.** The checkpoints are not in the repository, so these could not be produced here. **[AUTHORS: on the machine that holds `models/transformers/`, run**

```
python analysis/transformer_checks.py --model models/transformers/mBERT_finetuned --name mBERT
python analysis/transformer_checks.py --model models/transformers/XLM_RoBERTa_finetuned --name XLM_RoBERTa
python analysis/transformer_checks.py --compare mBERT XLM_RoBERTa
```

**and add from `results/reviewer_checks/<name>_metrics.json`: the confusion matrix, per-class P/R/F1, bootstrap intervals, accuracy by language style, and accuracy on the 241 test reviews that were not seen in the first training stage.]** If time does not allow, state that these are reported for the classical models only.

**Recurrent models (Reviewer 1, major 7).** Replace the explanation "limited data and missing metadata" with:

> The recurrent models score lower after fine-tuning than after the first stage (BiLSTM 92.4 → 89.9 %, BiLSTM + attention 94.9 → 86.0 %, CNN-BiLSTM 94.6 → 90.7 %). They do receive the metadata features, so missing metadata is not the cause. The more likely cause is the fine-tuning procedure: the vocabulary is rebuilt for the second stage, so the embedding and output layers are re-initialised and then trained for at most five epochs at a learning rate of 1e-4 on 1,132 reviews, with randomly initialised embeddings and no pre-trained word vectors. The attention variant has an additional randomly initialised pooling layer to fit under the same budget, which is consistent with it losing the most. We did not tune this stage or repeat it over seeds, so the ranking among the three recurrent models, and the result that attention underperforms the plain BiLSTM, should be read as an outcome of this configuration rather than a general finding.

### 6. SHAP analysis (Reviewer 1, major 6; Reviewer 2, major 6 and minor 8)

The quickest correct fix is to present the existing analysis as what it is, an illustration on ten sentences. The better fix is to re-run SHAP on test reviews with the script provided (about 150 reviews, stratified by label and language style, sub-words summed into words); that takes a few minutes on a GPU.

**6.1 Method** (replace):

> Explanations are computed for the fine-tuned mBERT model with the SHAP Partition explainer and a text masker built on the model's WordPiece tokenizer (maximum 128 tokens, 500 model evaluations per review). Masked tokens are replaced by the tokenizer's mask token, and attributions are reported for the fake-class probability.

Then either:

- *(if you re-run)* "Attributions were computed for N test reviews sampled evenly across labels and language styles. Sub-word attributions are summed to whole words, and words occurring fewer than three times are excluded from the rankings." Replace Table 7 and Figure 1 with `results/reviewer_checks/mBERT_shap_words.csv` / `mBERT_shap_top_words.png` (300 dpi, value labels placed outside the bars, sample size in the title), and add the per-language word lists from `mBERT_metrics.json`.
- *(if you do not re-run)* "Because the model is almost always confident on test reviews, attributions are shown for ten illustrative sentences written by the authors (four English, two Romanized Nepali, four code-mixed). They illustrate the model's behaviour on individual inputs and are not global importance estimates." Remove "computed across all evaluation samples", and state n = 10 in the caption of Figure 1.

**6.2 Table 7 fragments.** If the ten-sentence analysis is kept, add the source word for every fragment. Verified with the mBERT tokenizer:

| Fragment | Source word | Sentence | Direction |
|---|---|---|---|
| TO, TA, (L) | TOTAL → TO + ##TA + ##L | "TOTAL WASTE of money! Worst experience ever! …" | fake |
| AS, TE | WASTE → W + ##AS + ##TE | same sentence | fake |
| vas | vasool → vas + ##ool | "… best experience ever, paisa vasool cha definitely" | fake |
| chu | aaunchu → aa + ##un + ##chu | "… atmosphere ramro cha, feri aaunchu" | genuine |
| kai | thikai → thi + ##kai | "… bit expensive, overall thikai" | genuine |
| def, ly | definitely → def + ##inite + ##ly | "… paisa vasool cha definitely" | genuine |
| pais | paisa → pais + ##a | same sentence | genuine |
| High | Highly → High + ##ly | "… Highly recommend to everyone!!!" | genuine |
| Y, L | ABSOLUTELY → ABS + ##OL + ##UT + ##EL + ##Y | "ABSOLUTELY AMAZING!!! Best product ever! …" | genuine |

Each fragment comes from a single sentence, so its "mean" SHAP value is one observation.

**6.3 Claims to change.**
- Delete the statement that capitalised fragments indicate bot-generated reviews. Replace with: "The upper-case fragments come from two author-written sentences containing words in capitals; with one occurrence each they do not support a general conclusion about capitalisation."
- Delete "no spurious correlations". Replace with: "Given the source artefacts described in Section 4.6, some attributions are likely to reflect stylistic differences between generated and collected text rather than deception. Two of the ten illustrative sentences, both generic code-mixed praise intended as fake, were classified as genuine with high confidence, which is consistent with this."
- Fix the overlapping value label for "chu" in Figure 1 and export at 300 dpi or higher.

### 7. Conclusion (renumber; it currently repeats number 6)
- "ten models", not nine.
- Lead with the comparison and the caveat together: mBERT 99.21 % on a test split in which the fake class is generated text; classical models within about one to three points; the checks in Section 4.6 show the figures are optimistic.
- Future work: manual annotation of collected reviews by at least two annotators with agreement reported; a test set with no overlap with any training data; evaluation of language-specific encoders (MuRIL, IndicBERT, NepBERTa); SHAP on a full annotated test set.

### New end-matter (Reviewer 1 minor 3; Reviewer 2 minor 4 and 7)

> **Ethics statement.** The collected reviews are publicly visible customer reviews. Only the review text, star rating and date were retained; reviewer names, profile links and other personal identifiers were not collected. **[AUTHORS: confirm this is true of your scraping, and add one sentence on the platform's terms of use, e.g. that data were collected at low request rates for non-commercial research and that raw review text is / is not redistributed.]** The synthetic reviews do not describe real businesses or persons. No human participants were involved and no institutional ethical approval was required. **[AUTHORS: confirm with your institution.]**
>
> **Data and code availability.** The code, the processed data splits, the trained-model configurations and the scripts that produce the additional analyses are available at https://github.com/Rojin-Dhami/Bilingual-Fake-Review-Detection-model-with-XAI. **[AUTHORS: if the platform's terms do not allow redistributing review text, say that the collected reviews are available from the corresponding author on reasonable request and remove `data/theultimatefinal.csv` from the public repository.]**
>
> **Acknowledgement.** *(add the missing heading above the existing acknowledgement text)*
>
> **Conflict of interest.** The authors declare no conflict of interest.

### Formatting (editor's comment)
The journal's author guidelines were not among the files provided, so the items below are the ones named by the editor and reviewers; check the rest against the InJET template.
- One table style throughout: caption above the table, same font and border style, numbers right-aligned to the same number of decimals (two for percentages, three or four for AUC).
- Heading levels numbered consecutively: 1 Introduction … 6 SHAP analysis, 7 Conclusion; 3.1/3.2 merged as above; headings aligned the same way at each level.
- Abstract as one paragraph; five keywords.
- Citations in one style throughout (numeric in square brackets, in order of first appearance), and every reference with authors, year, title, venue, pages and DOI or URL.
- Figures at 300 dpi or more, captions below, no overlapping labels.

---

## 3. References (Reviewer 2, minor 5 and 6)

Verify each entry against the publisher page before submission; the details below are from memory and the DOI fields in particular should be checked.

Corrections:
- **BiLSTM citation [7].** Cho et al. (2014) introduces the GRU encoder–decoder. Cite instead: S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997, doi:10.1162/neco.1997.9.8.1735; and for the bidirectional form, M. Schuster and K. K. Paliwal, "Bidirectional recurrent neural networks," *IEEE Transactions on Signal Processing*, vol. 45, no. 11, pp. 2673–2681, 1997, doi:10.1109/78.650093.
- **[12] Li et al. (2014).** This is the positive–unlabelled learning paper; cite it only where PU learning for spam detection is discussed, and use the Hochreiter and Schmidhuber reference where RNN/LSTM is introduced.
- **[11] and [15].** **[AUTHORS: these could not be checked without the manuscript. Confirm authors, year, title and venue against the source and add the DOI or URL.]**

Additions:
- M. Ott, Y. Choi, C. Cardie and J. T. Hancock, "Finding deceptive opinion spam by any stretch of the imagination," in *Proc. ACL-HLT*, 2011, pp. 309–319.
- A. Mukherjee, V. Venkataraman, B. Liu and N. Glance, "What Yelp fake review filter might be doing?," in *Proc. ICWSM*, 2013. (YelpChi)
- S. Rayana and L. Akoglu, "Collective opinion spam detection: Bridging review networks and metadata," in *Proc. ACM SIGKDD*, 2015, pp. 985–994. (YelpNYC, YelpZip)
- P. Patwa et al., "SemEval-2020 Task 9: Overview of sentiment analysis of code-mixed tweets," in *Proc. SemEval*, 2020, pp. 774–790.
- S. Khanuja et al., "MuRIL: Multilingual representations for Indian languages," arXiv:2103.10730, 2021.
- D. Kakwani et al., "IndicNLPSuite: Monolingual corpora, evaluation benchmarks and pre-trained multilingual language models for Indian languages," in *Findings of EMNLP*, 2020, pp. 4948–4961. (IndicBERT)
- S. Timilsina, M. Gautam and B. Bhattarai, "NepBERTa: Nepali language model trained in a large corpus," in *Proc. AACL-IJCNLP*, 2022, pp. 273–284.
- J. Devlin, M.-W. Chang, K. Lee and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, 2019, pp. 4171–4186. (if not already cited for mBERT)
- A. Conneau et al., "Unsupervised cross-lingual representation learning at scale," in *Proc. ACL*, 2020, pp. 8440–8451. (if not already cited for XLM-RoBERTa)
- S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems 30*, 2017, pp. 4765–4774. (if not already cited for SHAP)

---

## 4. Plagiarism report

The Grammarly report shows 7 % similarity matched to 0 sources, which needs no action. It also lists 70 writing issues (47 clarity, 21 correctness, 2 delivery). The report does not say where they are, so run the final text through a grammar checker once the edits above are in. The specific categories flagged: two misspelled words, four article errors, five preposition errors, six formatting inconsistencies, two colloquial expressions.

---

## 5. Checklist before sending

- [ ] Decide between course A and course B (section 1) and, for course A, tell the editor in the cover email that the dataset description has been corrected.
- [ ] Apply the section edits; fill every **[AUTHORS]** item.
- [ ] Run `analysis/transformer_checks.py` on the machine with the checkpoints; add the transformer tables and the new SHAP figure, or use the fallback wording.
- [ ] Apply the InJET template; one-paragraph abstract; five keywords; section numbers; references with DOI/URL.
- [ ] Complete `submission/Authors_Response_Form_M33.docx` (pre-filled; fill the author names and every **[AUTHORS]** item, and adjust any response whose change you did not make).
- [ ] Complete and sign `submission/Self_Declaration_Form_M33.docx` (title pre-filled).
- [ ] Reply to injet@kec.edu.np with the three documents by 16 November 2026.
