"""Fill the InJET forms from the journal's blank templates.

    python submission/fill_forms.py <blank response form.docx> <blank self-declaration form.docx>

Edit the RESPONSES below, re-run, then complete the [AUTHORS] items in Word.
"""
import copy
import sys
from pathlib import Path

import docx
from docx.shared import Pt

HERE = Path(__file__).resolve().parent
TITLE = ("Bilingual Fake Review Detection: A Multilingual Approach for English, "
         "Romanized Nepali, and Code-Mixed Text with Explainable AI")
AUTHORS = "[AUTHORS: full names of all authors, in the order used in the manuscript]"

R1 = [
    ("Major 1. The annotation process needs to be documented rigorously: number of annotators and their linguistic "
     "backgrounds; annotation guidelines with examples; inter-annotator agreement; how disagreements were resolved; "
     "distribution of reviews by platform, language style and domain; duplicate or near-duplicate reviews across "
     "train/test splits; ethical approval, platform terms of use and anonymization.",
     "We thank the reviewer for this comment. In preparing the response we re-examined our data pipeline and found that "
     "the submitted manuscript described the labelling incorrectly. No manual annotation was carried out. The 955 genuine "
     "reviews are reviews collected from [AUTHORS: platform(s)], which we treated as genuine without verifying them "
     "individually, and the 933 fake reviews are synthetically generated. Annotator details and inter-annotator agreement "
     "therefore cannot be reported, and the claim of manual annotation has been removed. Section 3 has been rewritten to "
     "describe the corpus construction exactly and now gives the distribution by language style (new Table X). A platform "
     "or domain breakdown is not available because the collected reviews carry no domain field. Duplicate analysis is "
     "reported in the new Section 4.6: after case and punctuation normalisation, 6 of the 378 test reviews are identical "
     "to a training review and 16 in total are near-duplicates; in addition, 137 of the 187 fake test reviews also occur "
     "in the first-stage training data of the neural models. An ethics statement covering data collection, terms of use "
     "and anonymisation has been added before the references."),
    ("Major 2. The current definition of \"fake\" is broad and somewhat subjective. Please provide operational criteria "
     "and representative examples so that readers can judge label quality.",
     "Section 3.3 now gives an operational definition: a fake review is a generated review written to imitate one of four "
     "patterns (generic bot-like text, positive spam, negative attack, neutral filler), and a genuine review is a collected "
     "review. Representative examples of each class are included. We state explicitly that the labels encode the origin "
     "of the text and that no human judgement of deceptiveness was made."),
    ("Major 3. An accuracy of 99.21% and ROC-AUC of 0.9990 on a manually annotated real-world multilingual review dataset "
     "is unusually high. The authors should check: fitting TF-IDF or normalization steps before the train/test split; "
     "duplicate or near-duplicate reviews shared between training and test folds; same-reviewer or same-product leakage.",
     "The reviewer's concern is justified. (i) TF-IDF, the scaler and the encoders are fitted on the training split only; "
     "we confirmed this in the code. (ii) Duplicates: see the response to comment 1. (iii) Reviewer and product "
     "identifiers were not collected, so same-reviewer or same-product leakage cannot be measured; this is stated as a "
     "limitation. Beyond these, we identified the main reasons for the high accuracy and report them in the new Section "
     "4.6: the label coincides with the source of the text (collected versus generated), so that the metadata features "
     "alone give 87-92% accuracy; a text-only classifier labels 68.1% of generated genuine-style reviews as fake; and 73.3% "
     "of the fake test reviews were present in the first-stage training data of the neural models. The abstract, results "
     "and conclusion now present the accuracies as optimistic figures obtained on partly synthetic data, and the phrase "
     "\"manually annotated real-world dataset\" has been removed."),
    ("Major 4. Also report confusion matrices, per-class precision/recall/F1, confidence intervals, and statistical "
     "significance tests. An ablation study with and without engineered metadata is essential.",
     "Added. New Table Y reports the confusion matrix, per-class precision, recall and F1, and bootstrap 95% confidence "
     "intervals for the classical models, with a confusion-matrix figure. New Table Z reports the ablation (TF-IDF with "
     "metadata, TF-IDF only, metadata only) on the test split and under repeated stratified 5-fold cross-validation "
     "(mean and standard deviation). Exact McNemar tests between models are reported in Section 5. "
     "[AUTHORS: state whether the same figures were added for mBERT and XLM-RoBERTa using analysis/transformer_checks.py, "
     "or that they are reported for the classical models only.]"),
    ("Major 5. Provide clarification about: hyperparameter search space; random seeds and number of runs; early stopping "
     "criteria; computational environment.",
     "Section 4.3 now contains a configuration table with the search space and selected values for every model, and "
     "Section 4.4 states the seed (42 for all splits and classical models), that each model was trained once, the early "
     "stopping rule for the recurrent models (validation loss, patience 5 in the first stage and 3 in fine-tuning), that "
     "the transformers were trained for a fixed number of epochs without early stopping, and the hardware and library "
     "versions. [AUTHORS: confirm the hardware description was added.]"),
    ("Major 6. Section 6.1 says global SHAP values were computed across all evaluation samples, but Section 6.2 says SHAP "
     "analysis was conducted on 10 samples. Please resolve this contradiction. Specify the SHAP explainer used for mBERT, "
     "the baseline/reference input, tokenization details, maximum sequence length, and whether subword tokens were "
     "aggregated into words. Table 7 fragments such as \"TA\", \"vas\", \"chu\", \"kai\" and \"ly\" need to be mapped to "
     "original words and example reviews. Claims that capitalized fragments are \"bot-generated\" are speculative. A larger "
     "and more stable SHAP sample, plus per-language explanation examples, would be much more convincing.",
     "The contradiction has been resolved: the statement in Section 6.1 was wrong, and the analysis used 10 illustrative "
     "sentences written by the authors. Section 6.1 now specifies the method: SHAP Partition explainer with a text masker "
     "built on the mBERT WordPiece tokenizer, masked tokens replaced by the mask token, maximum length 128, 500 model "
     "evaluations per review, attributions for the fake-class probability. [AUTHORS: choose one. EITHER: We re-ran the "
     "analysis on N test reviews sampled evenly across labels and language styles, summed sub-word attributions into "
     "words, replaced Table 7 and Figure 1, and added per-language word lists. OR: We now present the analysis as "
     "illustrative rather than global, and Table 7 maps each fragment to its source word and sentence (for example TA "
     "from TOTAL, vas from vasool, chu from aaunchu, kai from thikai, ly from definitely).] The claim that capitalised "
     "fragments indicate bot-generated text has been removed."),
    ("Major 7. CNN-BiLSTM, BiLSTM, and BiLSTM+Attention underperform traditional ML and transformers. The authors "
     "attribute this to limited data and missing metadata, but this is not empirically tested. Please report deep model "
     "hyperparameters, embedding initialization, class weighting, early stopping, and tuning procedure. Also discuss why "
     "attention underperforms the base BiLSTM; this may be an optimization issue rather than a general finding.",
     "The hyperparameters are now in the configuration table of Section 4.3: randomly initialised trainable 128-dimensional "
     "embeddings, two-layer BiLSTM with hidden size 128, dropout 0.3, Adam, unweighted cross-entropy, early stopping on "
     "validation loss, no hyperparameter search. We have also corrected the explanation. The recurrent models do receive "
     "the metadata features, so missing metadata is not the cause. In fine-tuning the vocabulary is rebuilt, so the "
     "embedding and output layers are re-initialised and trained for at most five epochs at a learning rate of 1e-4 on "
     "1,132 reviews. We agree with the reviewer that the weaker result of the attention variant is most plausibly an "
     "optimisation effect of this configuration, and the text now says so and no longer presents it as a general finding."),
    ("Minor 1. Abstract in one paragraph.", "Done. The abstract has been rewritten as a single paragraph."),
    ("Minor 2. Limit keywords to 5-6 words.", "Done. Five keywords are now given."),
    ("Minor 3. Include an ethics statement and data availability statement.",
     "Both statements have been added before the references."),
    ("Minor 4. Fix the duplicate section numbering: Section 3.1/3.2 can be combined.",
     "Sections 3.1 and 3.2 have been merged and the section numbering has been corrected throughout."),
]

R2 = [
    ("Major 1. Annotation reliability: number of annotators, inter-annotator agreement and how disagreements were "
     "resolved; discussion of label subjectivity; how \"implausible reviewer profiles\" were judged when personal "
     "identifiers were excluded; star rating is used both as a labelling cue and as a model feature.",
     "We thank the reviewer. On re-examining our pipeline we found that the submitted manuscript described the labelling "
     "incorrectly: no manual annotation was performed. Genuine reviews are collected reviews treated as genuine, and fake "
     "reviews are synthetically generated, so agreement statistics cannot be reported. Section 3 has been rewritten "
     "accordingly, and the limits of these labels are discussed in Sections 3.3 and 4.6. The sentence about implausible "
     "reviewer profiles has been removed; no profile information was collected. Star rating was not a labelling cue, but "
     "for the generated fake reviews that lacked a rating it was sampled from a distribution conditioned on the fake "
     "pattern, so it is correlated with the label by construction. This is now stated in Section 3.4, and the ablation "
     "(Table Z) shows results without metadata."),
    ("Major 2. Evaluation protocol and possible leakage: Table 1 mentions both an 80/20 split and 5-fold CV, while the "
     "result tables report 5-fold CV. State which protocol produced each result and whether hyperparameter tuning was "
     "kept separate from the test folds. Confirm that duplicate and near-duplicate reviews were removed before splitting.",
     "Section 4.5 and Table 1 now state the protocol: all reported results come from one fixed stratified 60/20/20 split "
     "of the evaluation corpus (1,132 / 378 / 378), not from 5-fold cross-validation. Five-fold cross-validation was used "
     "only for grid search on the first-stage training split, so tuning never touched the test split. Exact duplicate "
     "texts were removed before splitting. A stricter check for this revision found 6 test reviews identical to a "
     "training review after case and punctuation normalisation and 16 near-duplicates in total. We also found that 137 "
     "of the 187 fake test reviews occur in the first-stage training data used to initialise the neural models. These "
     "findings are reported in Section 4.6 and the conclusions have been moderated."),
    ("Major 3. Language-wise breakdown: number of English, Romanized Nepali and code-mixed reviews, and results of the "
     "best models for each language group. A breakdown by platform or domain would also be helpful.",
     "New Table X gives the counts by language style and class (English 339 genuine / 262 fake; Romanized Nepali 257 / "
     "227; code-mixed 359 / 444). New Table W gives accuracy by language style for the classical models. "
     "[AUTHORS: state whether per-language results for mBERT and XLM-RoBERTa were added.] A domain breakdown is not "
     "possible for the evaluation corpus because the collected reviews have no domain field; this is stated in the text."),
    ("Major 4. Metrics reporting: recall is identical to accuracy in all tables, suggesting weighted averages, whereas "
     "Section 4.5 states macro F1. Add the confusion matrix or per-class results for the best model and mean and standard "
     "deviation across folds. The claim that the mBERT vs XLM-R difference is \"statistically meaningful\" should be "
     "supported by a test or softened.",
     "The reviewer is correct: the tables report weighted averages. Section 4.5 and the table captions have been "
     "corrected. Per-class results and confusion matrices are given in Table Y, and mean and standard deviation under "
     "repeated 5-fold cross-validation in Table Z, for the classical models. [AUTHORS: add the mBERT confusion matrix if "
     "produced.] The claim about mBERT and XLM-RoBERTa has been withdrawn: the two models differ on two of the 378 test "
     "reviews, which is not statistically significant."),
    ("Major 5. Fairness of model comparison: traditional ML models use engineered metadata while deep learning and "
     "transformer models use text only. Add an ablation (e.g., ML with TF-IDF only) or a clear note. Add implementation "
     "details for the deep learning models. Clarify how the per-language TF-IDF would assign a language to a new review.",
     "The ablation has been added (Table Z): without metadata the classical models change by between +1.1 and -5.6 points. "
     "We also corrected two statements. First, the recurrent models do receive the metadata vector; only the transformers "
     "are text-only. Second, there is no per-language TF-IDF: a single TF-IDF vectoriser (unigrams and bigrams, 8,000 "
     "features) is fitted on the training split, so no language assignment is needed for it. The language-style label is, "
     "however, one of the metadata features and must be supplied or predicted for a new review; this is now stated. "
     "Implementation details for the recurrent models (embedding type and size, sequence length, epochs, learning rate, "
     "hidden sizes) are in the configuration table of Section 4.3."),
    ("Major 6. SHAP analysis: Section 6.1 mentions \"all evaluation samples\" while Section 6.2 states 10 samples. Expand "
     "the analysis or present it as illustrative and soften the claim of \"no spurious correlations\". Interpret subword "
     "fragments (TA, TO, AS, TE) more cautiously. The uppercase tokens suggest lowercasing was not applied for mBERT; "
     "correct the preprocessing description.",
     "The statement in Section 6.1 was wrong and has been corrected; the analysis used 10 illustrative sentences. "
     "[AUTHORS: choose one. EITHER: The analysis has been re-run on N test reviews with sub-word attributions summed into "
     "words. OR: The analysis is now presented as illustrative.] The claim of no spurious correlations has been removed; "
     "given the source artefacts reported in Section 4.6, we now state that some attributions are likely to reflect "
     "stylistic differences between generated and collected text. The fragments are mapped to their source words (TO, TA "
     "from TOTAL; AS, TE from WASTE) and are no longer interpreted on their own. The reviewer is also right about "
     "lowercasing: the transformers use cased tokenizers on the original text. Section 4.1 now says that lowercasing "
     "applies only to the TF-IDF and recurrent models."),
    ("Minor 1. The paper states \"nine models\" but ten are evaluated. The term \"state-of-the-art\" should be softened.",
     "Corrected to ten models in the contributions and the conclusion. \"State-of-the-art\" has been replaced by \"the "
     "highest accuracy among the compared models\"."),
    ("Minor 2. The dataset size is described as \"approximately 6,000\" while exact counts are given; the platform lists "
     "differ between the Abstract, Section 3.1 and Table 1.",
     "Exact counts are now used throughout: an evaluation corpus of 1,888 reviews (955 collected genuine, 933 generated "
     "fake) and a synthetic first-stage corpus of 4,474 reviews. The earlier figures were inaccurate. The source of the "
     "collected reviews is now stated identically in the Abstract, Section 3 and Table 1. [AUTHORS: confirm the platform "
     "named.]"),
    ("Minor 3. Mention the tool used for sentiment polarity on Romanized Nepali / code-mixed text and how slang terms "
     "were identified.",
     "No sentiment-polarity feature is used in the experiments; the mention was an error and has been removed. Slang is "
     "detected by matching against a hand-compiled list of 51 English, Romanized Nepali and code-mixed slang terms, as "
     "now described in Section 3.4."),
    ("Minor 4. Add a brief statement on ethical aspects of data scraping and on the availability of the dataset and code.",
     "An ethics statement and a data and code availability statement have been added before the references."),
    ("Minor 5. The literature review could include recent code-mixed and Indic/Nepali NLP work (MuRIL, IndicBERT, "
     "NepBERTa, SemEval-2020 SentiMix) and standard fake review datasets (YelpChi/YelpNYC).",
     "A paragraph covering these has been added to Section 2, with the corresponding references."),
    ("Minor 6. Some references should be checked: [7] (Cho et al.) is not the right citation for BiLSTM; [12] (Li et al., "
     "2014) is on PU learning; verify [11] and [15] and add DOIs/URLs.",
     "BiLSTM is now cited to Hochreiter and Schmidhuber (1997) and Schuster and Paliwal (1997). Li et al. (2014) is cited "
     "only in the context of positive-unlabelled learning. [AUTHORS: confirm references 11 and 15 were verified.] DOIs or "
     "URLs have been added to all references."),
    ("Minor 7. Section numbering: the Conclusion is numbered 6, the same as the SHAP section, and should be 7. A heading "
     "for the Acknowledgement section is missing.",
     "The Conclusion is now Section 7 and an Acknowledgement heading has been added."),
    ("Minor 8. Figure 1: improve resolution, fix the overlapping value label for \"chu\", and state the number of samples.",
     "Figure 1 has been regenerated at 300 dpi with value labels placed outside the bars, and the caption states the "
     "number of explained reviews."),
    ("Editor's comment. The manuscript requires formatting improvements, including consistent table styling, proper "
     "alignment of headings and subheadings, and standardized citation and reference formatting throughout.",
     "The manuscript has been reformatted to the journal template: uniform table style and captions, consistent heading "
     "levels and alignment, and a single citation and reference style throughout."),
]


def set_cell(cell, text, size=12, bold=None):
    for p in cell.paragraphs[1:]:
        p._element.getparent().remove(p._element)
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.bold = bold


def fill_table(table, rows):
    while len(table.rows) - 1 < len(rows):
        table._tbl.append(copy.deepcopy(table.rows[-1]._tr))
    for i, (comment, response) in enumerate(rows, start=1):
        cells = table.rows[i].cells
        set_cell(cells[0], str(i))
        set_cell(cells[1], comment)
        set_cell(cells[2], response)


def main(response_tpl, declaration_tpl):
    d = docx.Document(response_tpl)
    set_cell(d.tables[1].rows[0].cells[2], TITLE, size=14)
    set_cell(d.tables[1].rows[1].cells[2], AUTHORS, size=14)
    fill_table(d.tables[2], R1)
    fill_table(d.tables[3], R2)
    d.save(HERE / "Authors_Response_Form_M33.docx")

    d = docx.Document(declaration_tpl)
    set_cell(d.tables[0].rows[0].cells[2], TITLE)
    d.save(HERE / "Self_Declaration_Form_M33.docx")


if __name__ == "__main__":
    main(*sys.argv[1:3])
