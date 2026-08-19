# Predicting Student Dropout from Higher Education

**Three classifiers compared on 4,424 enrolment records — and a look at why accuracy is the
wrong thing to optimise for a retention programme.**

Applied Machine Learning coursework, Heidelberg University. Multi-class prediction of student
outcome (dropout / still enrolled / graduate) in R, with recursive feature elimination and
cross-validated hyperparameter tuning.

![Model performance comparison](figures/model_comparison.png)

---

## Key findings

1. **The pruned decision tree wins on balance** — 76.8% accuracy, 74.4% precision, 0.672 F1 —
   beating both random forest (75.4%) and KNN (75.7%). The margins are small; no model dominates.

2. **Random forest buys recall at the cost of precision** (0.661 vs. 0.658 recall, 69.8% vs.
   74.4% precision). For a retention programme that trade is arguably the right one, which is
   exactly why a single headline accuracy number is not enough to pick a model.

3. **The strongest predictors are semester grades, not demographics.** Recursive feature
   elimination ranks second-semester curricular units approved first, followed by first-semester
   approvals and first-semester grade average. Age at enrolment and three binary financial /
   enrolment status flags round out the top ten.

4. **Which creates a timing problem.** The model is most accurate once two semesters of grades
   exist — by which point a struggling student is already most of a year in. See
   [Limitations](#limitations).

## Why this matters

Around 31% of students drop out of higher education across OECD countries, and 32% do so in this
dataset. Attrition is the education sector's churn problem: expensive, partly predictable, and
addressable only if you identify the at-risk population early enough to intervene. The modelling
question — rank a population by risk, then act on the top slice under a fixed budget — is
structurally the same one that customer churn and credit default models answer.

## Data

**[Predict Students' Dropout and Academic Success](https://doi.org/10.24432/C5MC89)** — UCI
Machine Learning Repository, Realinho et al. (2021), CC BY 4.0. Included in this repository as
`data/student_dropout.csv`.

| | |
|---|---|
| Observations | 4,424 |
| Variables | 37 — demographics, socio-economic background, enrolment details, first- and second-semester academic performance |
| Target | Three classes: Dropout (32%), Enrolled (18%), Graduate (50%) |

The class distribution is imbalanced, which the analysis handles through stratified splitting.

## Method

```
Preprocessing      Drop missing rows, encode categoricals, z-score standardise (KNN only)
Feature selection  Recursive feature elimination with random forest, 10-fold CV -> top 10 features
Split              80 / 20, stratified
Tuning             10-fold cross-validation
```

| Model | Tuned parameter | Selected |
|---|---|---|
| K-nearest neighbours | `k` over 3–15 | k = 15 |
| Decision tree | complexity parameter `cp` | cp = 0.00282 |
| Random forest | `mtry` over 2–6 | mtry = 3 |

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Decision tree** | **0.7678** | **0.7435** | 0.6582 | **0.6717** |
| Random forest | 0.7542 | 0.6981 | **0.6607** | 0.6699 |
| KNN | 0.7565 | 0.6949 | 0.6545 | 0.6613 |

Precision, recall and F1 are macro-averaged across the three classes.

The fitted tree is interpretable enough to read directly, which is part of why it is the
preferred model here:

![Pruned decision tree](figures/decision_tree.png)

## Limitations

These are the things I would change before anyone acted on this model:

- **Macro-averaged metrics hide the class that matters.** Averaging precision and recall over
  dropout, enrolled and graduate treats all three as equally important. A retention programme
  cares about **recall on the dropout class specifically** — that number is not reported here and
  should be.

- **Classification is the wrong output.** The operational decision is not "label this student"
  but "who gets a place in a support programme with N slots". Ranking students by predicted
  dropout probability and cutting at the budget line is more useful than a hard label, and lets
  the threshold reflect the real cost asymmetry — missing an at-risk student costs far more than
  offering support to someone who would have graduated anyway.

- **Imbalance is only handled by stratified splitting.** Class weights, resampling or a
  cost-sensitive loss would likely improve dropout-class recall.

- **The timing problem.** Second-semester performance is the single strongest predictor, so the
  model reaches full accuracy only after nearly a year of enrolment. A version restricted to
  information available *at enrolment* would be less accurate but far more actionable — and
  comparing the two would quantify exactly what early warning costs in precision.

- **Small effective differences.** The three models sit within 1.4 percentage points of each
  other on accuracy. With a single 80/20 split and no repeated cross-validation on the test set,
  that gap is inside the noise; repeated CV would be needed to call a winner properly.

## Reproducing

Requires R with `tidyverse`, `psych`, `caret`, `class`, `rpart`, `rpart.plot`, `randomForest`,
`nnet` and `reshape2`.

```r
source("analysis/dropout_models.R")
```

Run from the repository root — the script reads `data/student_dropout.csv` relative to it.

## Contents

```
analysis/dropout_models.R   Full pipeline: preprocessing, RFE, tuning, evaluation
data/student_dropout.csv    UCI dataset (CC BY 4.0)
figures/                    Pruned decision tree, model comparison chart
```

## References

OECD (2008). *Education at a Glance 2008: OECD Indicators*.

Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). Predict Students' Dropout and Academic Success [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89

## Author

**Baojing Cai** — M.Sc. Economics, Heidelberg University

Code is MIT-licensed (see [LICENSE](LICENSE)). The dataset is CC BY 4.0 and remains under its
original terms.
