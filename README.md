# Bilingual Fake Review Detection with Explainable AI (XAI)

A machine learning and deep learning framework for detecting **fake reviews in bilingual text data** using traditional ML models, neural networks, and transformer-based language models. The system integrates **Explainable AI using SHAP** to interpret model predictions and understand feature contributions.

---

## 📌 Project Overview

Online platforms are increasingly affected by **fake or deceptive reviews**, which mislead users and damage trust. This project focuses on detecting such reviews in **bilingual textual data** using multiple modeling approaches and interpreting predictions with **Explainable AI (XAI)** techniques.

The system evaluates three categories of models:

* **Traditional Machine Learning Models**
* **Deep Neural Network Models**
* **Transformer-based Language Models**

To improve transparency and interpretability, **SHAP (SHapley Additive exPlanations)** is used to explain predictions made by the models.

---

## 🚀 Key Features

* Bilingual Fake Review Detection
* Comparison of **ML, Deep Learning, and Transformer models**
* Model interpretability using **SHAP**
* Ensemble learning for improved performance
* Modular training pipeline
* Explainable prediction outputs

---

## 🧠 Models Used

### Traditional Machine Learning Models

* Logistic Regression
* Linear SVM
* Random Forest
* XGBoost
* Voting Ensemble Classifier

These models rely on **vectorized textual features** such as TF-IDF.

---

### Deep Learning Models

* BiLSTM
* BiLSTM with attention
* CNN-BiLSTM Hybrid

These models capture **contextual and sequential patterns** in text.

---

### Transformer Models

* mBERT (Multilingual BERT)
* XLM-RoBERTa

These pretrained transformer architectures are fine-tuned for the **fake review classification task**.

---

## 🧾 Explainable AI (XAI)

To interpret model predictions, **SHAP (SHapley Additive Explanations)** is used.

SHAP helps to:

* Identify **important words contributing to predictions**
* Understand **why a review is classified as fake or genuine**
* Provide **model transparency**

Example insights provided by SHAP:

* Feature importance plots
* Token contribution visualizations
* Local explanation for individual predictions

---



---

## 📊 Dataset

Labels: **0 = genuine**, **1 = fake**. Language styles: English, Romanized Nepali, code-mixed.

| Corpus | Files | Size | Genuine class | Fake class |
| --- | --- | --- | --- | --- |
| Evaluation ("real" / fine-tuning) | `data/processed/real_{train,val,test}.csv` | 1,888 (1,132 / 378 / 378) | 955 collected reviews (`data/theultimatefinal.csv`), treated as genuine without individual verification | 933 synthetically generated reviews sampled from `data/data.json` and `data/synthetic_fake_reviews.csv` |
| First-stage (pre-training) | `data/processed/syn_{train,val,test}.csv` | 4,474 (3,579 / 447 / 448) | 2,184 generated genuine-style reviews (`data/G_review*.csv`) | 2,290 generated fake-style reviews |

No manual fake/genuine annotation was performed: in the evaluation corpus the label coincides with the origin of the text (collected vs. generated). See **Known limitations** below before relying on the reported accuracies.

Preprocessing (`notebooks/preprocessing.ipynb`): exact-duplicate removal, stratified splitting on label × language style, metadata features (length, punctuation, slang lexicon match, star rating, language style), TF-IDF (1–2-grams) fitted on the training split for the classical models, and sub-word tokenization for the transformers (cased, max length 128).

---

## ⚠️ Known limitations

`analysis/reviewer_checks.py` (output in `results/reviewer_checks/`) shows that the headline accuracies are optimistic:

* Metadata features alone reach 87–92 % test accuracy, because collected and generated reviews differ in length, punctuation and rating distribution.
* A text-only classifier trained on the evaluation corpus labels 68 % of the generated *genuine-style* reviews as fake, i.e. the models largely separate generated text from collected text.
* 137 of the 187 fake reviews in the evaluation test split also occur in `syn_train.csv`, which the two-stage neural models are pre-trained on.

```bash
pip install statsmodels                       # extra dependency for the checks
python analysis/reviewer_checks.py            # classical models: leakage, ablation, per-language, CV, McNemar
python analysis/transformer_checks.py --help  # same checks + word-level SHAP for saved transformer checkpoints
```

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/Rojin-Dhami/Bilingual-Fake-Review-Detection-model-with-XAI.git

```

Create virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```


## 🔍 Model Explainability with SHAP



This will generate:

* SHAP summary plots
* Feature importance visualizations
* Individual prediction explanations

---

## 📈 Evaluation Metrics

The models are evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix


---

## 🧪 Experimental Comparison

The project compares:

| Model Type    | Models                                                  |
| ------------- | ------------------------------------------------------- |
| ML            | Logistic Regression, Linear SVM, Random Forest, XGBoost |
| Ensemble      | Voting Classifier                                       |
| Deep Learning | BiLSTM, BiLSTM + attention, CNN-BiLSTM                  |
| Transformers  | mBERT, XLM-RoBERTa                                      |

---

## 📌 Applications

* E-commerce platforms
* Online review platforms
* Social media monitoring
* Trust and credibility analysis

---

## 🔮 Future Improvements

* Larger multilingual datasets
* Attention visualization
* Deployment via API
* Real-time fake review detection system

---

## 👨‍💻 Author

**Rojin Dhami**

AI/ML Enthusiast working on Natural Language Processing and Explainable AI.

---
## 📜 License

This project is licensed under the **MIT License**.
