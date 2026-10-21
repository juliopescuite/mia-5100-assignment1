# %% [markdown]
# # MIA 5100 Machine Learning — Assignment 1
# ## Part 2: Model Development & Evaluation (20 marks)
# ## Part 3: Model Comparison (30 marks)
#
# **Goal.** Predict the appointment status (`NoShow`: 1 = the patient missed the
# appointment, 0 = the patient attended) using the clean dataset produced in Part 1
# (`medicalcentre_clean.csv`).
#
# * **Part 2** builds a Naïve Bayes classifier on a 70 % / 30 % train-test split, checks it
#   for overfitting and tunes it with `GridSearchCV`.
# * **Part 3** trains two ensemble models (Random Forest and XGBoost) on the **same**
#   split, compares every model on Accuracy, Sensitivity, Specificity and F1, and runs a
#   ROC / AUC analysis.
#
# **Positive class.** Throughout this notebook the positive class is **1 = No-show**, because
# that is the event the medical centre wants to catch. So:
# * **Sensitivity** (recall, true positive rate) = share of real no-shows that the model flags.
# * **Specificity** (true negative rate) = share of patients who attended and were correctly
#   predicted to attend.
#
# Code comments explain the key steps. Each section ends with a **Note / Conclusion** block
# that interprets the result.

# %% [markdown]
# ### 0. Setup: imports, paths and data loading

# %%
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, recall_score, f1_score, precision_score,
                             confusion_matrix, classification_report, roc_curve, roc_auc_score)

# XGBoost is optional (pre-installed in Colab); without it only Random Forest is compared
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost not installed: run `pip install xgboost` to include it in the comparison")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")

# Fixed seed for a reproducible split, CV folds and ensembles
RANDOM_STATE = 42

# Script folder when run as a script, current folder in a notebook
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_PATH = BASE_DIR / "output" / "medicalcentre_clean.csv"
FIG_DIR = BASE_DIR / "output" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Detect Google Colab
try:
    from google.colab import files  # type: ignore
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# In Colab, upload the Part 1 CSV and move it to output/medicalcentre_clean.csv
if IN_COLAB and not DATA_PATH.exists():
    print("Please upload medicalcentre_clean.csv")
    uploaded = files.upload()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    os.replace(next(iter(uploaded)), DATA_PATH)

# Load the clean, fully numeric dataset from Part 1
df = pd.read_csv(DATA_PATH)
print("Clean dataset shape (rows, columns):", df.shape)
print(df.head())


# %%
def save_and_show(fig, name):
    """Save a figure to output/figures and display it."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=120)
    plt.show()
    plt.close(fig)


def evaluate(y_true, y_pred, y_score=None):
    """Return Accuracy, Sensitivity, Specificity, Precision, F1 (and AUC if scores are given)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    scores = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),  # TP / (TP + FN)
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,                        # TN / (TN + FP)
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }
    if y_score is not None:
        scores["AUC"] = roc_auc_score(y_true, y_score)
    return scores


def plot_confusion(y_true, y_pred, title, name):
    """Plot a labelled confusion matrix (rows = actual, columns = predicted)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Attended (0)", "No-show (1)"], yticklabels=["Attended (0)", "No-show (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    save_and_show(fig, name)


# %% [markdown]
# ### 2.1 Train-test partition (70 % / 30 %)

# %%
# Features and target (1 = no-show, 0 = attended)
X = df.drop(columns=["NoShow"])
y = df["NoShow"]
# Imbalanced classes: about 80 % attended / 20 % no-show
print("Class distribution (share):\n", y.value_counts(normalize=True).round(3))

# %%
# 70/30 split, stratified so both sets keep the same no-show rate
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, " Test:", X_test.shape)
print(f"No-show rate - train: {y_train.mean():.3f}   test: {y_test.mean():.3f}")

# %% [markdown]
# **Note / Conclusion — 2.1**
# * 70 % of the appointments are used to fit the models and 30 % are held out. The test set is
#   never used for training or tuning, so it acts as unseen "future" data.
# * The split is **stratified**: both sets have the same ~20 % no-show rate. Without
#   stratification a random split could change the class balance and distort the metrics.
# * The same `X_train / X_test` partition is reused for every model in Parts 2 and 3, so the
#   comparison is fair.
# * Part 1 already made every feature numeric and scaled `Age`. Gaussian Naïve Bayes models
#   each feature separately with its own mean and variance, and tree ensembles split on
#   thresholds, so neither needs more scaling.

# %% [markdown]
# ### 2.2 Naïve Bayes classifier (baseline)
#
# Naïve Bayes applies Bayes' theorem and assumes the features are independent given the class:
#
# $P(\text{NoShow} \mid x_1..x_n) \propto P(\text{NoShow}) \prod_i P(x_i \mid \text{NoShow})$
#
# `GaussianNB` models each $P(x_i \mid \text{class})$ as a normal distribution. It suits this
# dataset because all features are numeric after Part 1, it trains in milliseconds on ~77k
# rows, and Part 1 already removed the highly correlated feature pair (`AgeGroup` / `AgeScaled`),
# which reduces the damage from the independence assumption.

# %%
# Baseline model: default settings, priors learned from the data
nb = GaussianNB()
nb.fit(X_train, y_train)

# Test-set labels and no-show probabilities (probabilities are used for ROC / AUC)
y_pred_nb = nb.predict(X_test)
y_prob_nb = nb.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred_nb, target_names=["Attended (0)", "No-show (1)"], digits=3))
plot_confusion(y_test, y_pred_nb, "Naïve Bayes (baseline) — test set", "06_cm_nb_baseline")

# %% [markdown]
# ### 2.3 Performance on the test set and overfitting check (train vs test)

# %%
# Training-set predictions, to compare against the test set
y_pred_nb_train = nb.predict(X_train)
y_prob_nb_train = nb.predict_proba(X_train)[:, 1]

# Train vs test metrics; a large positive gap would indicate overfitting
nb_fit_check = pd.DataFrame({
    "Train": evaluate(y_train, y_pred_nb_train, y_prob_nb_train),
    "Test": evaluate(y_test, y_pred_nb, y_prob_nb),
}).T
nb_fit_check.loc["Gap (train - test)"] = nb_fit_check.loc["Train"] - nb_fit_check.loc["Test"]
print(nb_fit_check.round(3))

# %% [markdown]
# **Note / Conclusion — 2.2 & 2.3**
# * **Test performance:** the baseline Naïve Bayes reaches **0.769 accuracy** but finds only
#   **17.8 % of the no-shows** (sensitivity 0.178). Its F1 for the no-show class is 0.237 and
#   its AUC is 0.687. Specificity is high (0.918) because the model predicts "attended" for
#   almost everyone.
# * Accuracy alone is misleading here. A model that always predicted "attended" would score
#   0.799 accuracy, higher than Naïve Bayes, and catch **zero** no-shows. That is why
#   sensitivity, specificity, F1 and AUC are reported as well.
# * **Overfitting check:** the train and test scores are almost the same. Every gap is below
#   0.01 in absolute value (e.g. F1 0.239 train vs 0.237 test, AUC 0.683 vs 0.687), so the model
#   **does not overfit**. This is expected. Naïve Bayes
#   learns only a mean and a variance per feature and class, so it has too few parameters to
#   memorise the training data.
# * Its weakness is **underfitting (bias)**, not variance. The independence and normality
#   assumptions are too simple for these features (e.g. `Neighbourhood` is a label-encoded
#   category, not a bell curve), so it cannot draw a complex decision boundary.

# %% [markdown]
# ### 2.4 Hyper-parameter tuning with GridSearchCV
#
# `GaussianNB` has two parameters:
# * **`var_smoothing`** — a fraction of the largest feature variance added to every variance.
#   It stabilises the estimate when a feature is nearly constant (e.g. `ScheduledYear`) and
#   smooths the Gaussian curves. Searched on a log scale from 1e-12 to 1.
# * **`priors`** — the class prior probabilities. By default they are learned from the data
#   (≈ 80 / 20), which pushes predictions toward "attended". Equal priors `[0.5, 0.5]` move the
#   decision threshold so that more no-shows are flagged.
#
# The search is scored on **F1** of the no-show class, because the business cares about catching
# no-shows without too many false alarms, and accuracy would just reward predicting "attended".
# 5-fold **stratified** cross-validation is run on the **training set only**. The test set stays
# untouched for the final evaluation.

# %%
# 25 smoothing values x 2 prior settings = 50 candidates
param_grid = {
    "var_smoothing": np.logspace(-12, 0, 25),
    "priors": [None, [0.5, 0.5]],  # None = learned from data
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
# Score by no-show F1; the best model is refitted on the full training set
nb_grid = GridSearchCV(
    estimator=GaussianNB(),
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True,
)
nb_grid.fit(X_train, y_train)

print("Best parameters:", nb_grid.best_params_)
print(f"Best cross-validated F1: {nb_grid.best_score_:.3f}")

# %%
# Plot mean CV F1 against var_smoothing, one line per prior setting
cv_res = pd.DataFrame(nb_grid.cv_results_)
cv_res["priors_label"] = cv_res["param_priors"].apply(lambda p: "learned (≈80/20)" if p is None else "equal (50/50)")
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, grp in cv_res.groupby("priors_label"):
    ax.plot(grp["param_var_smoothing"].astype(float), grp["mean_test_score"], marker="o", label=label)
ax.set_xscale("log")
ax.set_xlabel("var_smoothing (log scale)")
ax.set_ylabel("Mean 5-fold CV F1 (no-show)")
ax.set_title("GridSearchCV — Gaussian Naïve Bayes")
ax.legend(title="Class priors")
save_and_show(fig, "07_nb_gridsearch")

# %%
# Tuned model: predictions on test and train sets
nb_tuned = nb_grid.best_estimator_
y_pred_nbt = nb_tuned.predict(X_test)
y_prob_nbt = nb_tuned.predict_proba(X_test)[:, 1]
y_pred_nbt_train = nb_tuned.predict(X_train)
y_prob_nbt_train = nb_tuned.predict_proba(X_train)[:, 1]

# Baseline vs tuned on test, plus tuned on train for the overfitting check
nb_compare = pd.DataFrame({
    "NB baseline (test)": evaluate(y_test, y_pred_nb, y_prob_nb),
    "NB tuned (test)": evaluate(y_test, y_pred_nbt, y_prob_nbt),
    "NB tuned (train)": evaluate(y_train, y_pred_nbt_train, y_prob_nbt_train),
}).T
print(nb_compare.round(3))
plot_confusion(y_test, y_pred_nbt, "Naïve Bayes (tuned) — test set", "08_cm_nb_tuned")

# %% [markdown]
# **Note / Conclusion — 2.4**
# * GridSearchCV picked **equal priors `[0.5, 0.5]`** with **`var_smoothing` ≈ 3.2e-4**
#   (best cross-validated F1 = 0.421). The plot shows the prior matters most: every 50/50
#   model beats every learned-prior model. The equal prior cancels the 80/20 class imbalance,
#   so the model stops defaulting to "attended". Moderate smoothing (1e-5 to 1e-3) helps a
#   little more. Heavy smoothing flattens the Gaussians until the prior decides everything:
#   with learned priors and `var_smoothing` ≥ 1e-2, F1 drops to 0 because the model predicts
#   "attended" for every patient.
# * **Effect on the test set:** sensitivity rises from **0.178 to 0.649** and F1 from
#   **0.237 to 0.418**. In exchange, specificity falls from 0.918 to 0.633 and accuracy from
#   0.769 to 0.636, because more attending patients are now flagged as possible no-shows. For a
#   clinic deciding where to send reminders or over-book, catching about two-thirds of no-shows
#   is usually worth some false alarms.
# * AUC barely changes (0.687 → 0.693). The parameters mostly move the decision threshold and
#   do not change how the model *ranks* patients by risk. So the gain comes from a better
#   operating point, not from a better model.
# * The tuned model's train and test scores are still almost the same (F1 0.421 vs 0.418), so
#   tuning did **not** cause overfitting.

# %% [markdown]
# ### 3.1 Ensemble models on the same train-test partition
#
# Two ensembles of decision trees are trained on exactly the same `X_train / y_train`:
# * **Random Forest (bagging):** many deep trees, each grown on a bootstrap sample with a random
#   subset of features; their votes are averaged. This mainly reduces **variance**.
# * **XGBoost (boosting):** shallow trees added one after another, each correcting the errors of
#   the previous ones. This mainly reduces **bias**.
#
# Both handle the class imbalance by weighting the minority class, the same idea as the 50/50
# prior used for the tuned Naïve Bayes. That way all models are compared at a similar operating point.

# %%
# min_samples_leaf=5 limits memorisation; balanced_subsample up-weights no-shows in each bootstrap
rf = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=5,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_prob_rf = rf.predict_proba(X_test)[:, 1]
y_pred_rf_train = rf.predict(X_train)
y_prob_rf_train = rf.predict_proba(X_train)[:, 1]
plot_confusion(y_test, y_pred_rf, "Random Forest — test set", "09_cm_random_forest")

# %%
if HAS_XGB:
    # Up-weight no-shows by the attended / no-show ratio
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    # Shallow trees, small learning rate and row/column subsampling limit overfitting
    xgb = XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    xgb.fit(X_train, y_train)
    y_pred_xgb = xgb.predict(X_test)
    y_prob_xgb = xgb.predict_proba(X_test)[:, 1]
    y_pred_xgb_train = xgb.predict(X_train)
    y_prob_xgb_train = xgb.predict_proba(X_train)[:, 1]
    plot_confusion(y_test, y_pred_xgb, "XGBoost — test set", "10_cm_xgboost")

# %%
# Predictions per model: name -> (labels, probabilities)
test_preds = {
    "Naïve Bayes (baseline)": (y_pred_nb, y_prob_nb),
    "Naïve Bayes (tuned)": (y_pred_nbt, y_prob_nbt),
    "Random Forest": (y_pred_rf, y_prob_rf),
}
train_preds = {
    "Naïve Bayes (baseline)": (y_pred_nb_train, y_prob_nb_train),
    "Naïve Bayes (tuned)": (y_pred_nbt_train, y_prob_nbt_train),
    "Random Forest": (y_pred_rf_train, y_prob_rf_train),
}
if HAS_XGB:
    test_preds["XGBoost"] = (y_pred_xgb, y_prob_xgb)
    train_preds["XGBoost"] = (y_pred_xgb_train, y_prob_xgb_train)

# Overfitting check: train vs test F1 and AUC for every model
fit_rows = {}
for name in test_preds:
    tr = evaluate(y_train, *train_preds[name])
    te = evaluate(y_test, *test_preds[name])
    fit_rows[name] = {"Train F1": tr["F1"], "Test F1": te["F1"], "F1 gap": tr["F1"] - te["F1"],
                      "Train AUC": tr["AUC"], "Test AUC": te["AUC"], "AUC gap": tr["AUC"] - te["AUC"]}
print(pd.DataFrame(fit_rows).T.round(3))

# %% [markdown]
# **Note / Conclusion — 3.1**
# * Both ensembles beat Naïve Bayes on the test set on the threshold-free AUC (**0.744** Random
#   Forest, **0.743** XGBoost vs 0.687 / 0.693 for Naïve Bayes) and on F1 (0.436 and 0.455 vs at
#   most 0.418).
# * **Overfitting:**
#   * **Random Forest** clearly overfits. Its train AUC is 0.944 against 0.744 on test (gap 0.20),
#     and its train F1 is 0.720 against 0.436 (gap 0.28). The deep trees partly memorise the
#     training appointments, even with `min_samples_leaf=5`.
#   * **XGBoost** overfits only mildly (AUC gap 0.08, F1 gap 0.06). Its shallow trees, small
#     learning rate and row/column subsampling act as regularisation.
#   * **Naïve Bayes** has no gap but a lower ceiling. This is the bias-variance trade-off in
#     practice.
#   * Even with the gap, the Random Forest's *test* scores are still above Naïve Bayes, so its
#     extra flexibility still helps on new data. XGBoost gives about the same test AUC with much
#     less overfitting, so it is the more reliable of the two.

# %% [markdown]
# ### 3.2 Model comparison: Accuracy, Sensitivity, Specificity, F1

# %%
# Test-set metrics for every model
comparison = pd.DataFrame({name: evaluate(y_test, pred, prob) for name, (pred, prob) in test_preds.items()}).T
print(comparison.round(3))

# %%
# Best and worst model for each required criterion
criteria = ["Accuracy", "Sensitivity", "Specificity", "F1"]
best_worst = pd.DataFrame({
    "Best model": comparison[criteria].idxmax(),
    "Best score": comparison[criteria].max().round(3),
    "Worst model": comparison[criteria].idxmin(),
    "Worst score": comparison[criteria].min().round(3),
})
print(best_worst)

# %%
# Grouped bar chart of the four criteria per model
fig, ax = plt.subplots(figsize=(10, 5))
comparison[criteria].T.plot(kind="bar", ax=ax, width=0.8)
ax.set_ylim(0, 1)
ax.set_ylabel("Score (test set)")
ax.set_xticklabels(criteria, rotation=0)
ax.set_title("Model comparison on the 30 % test set")
ax.legend(title="Model", loc="upper left", bbox_to_anchor=(1.0, 1.0))
for container in ax.containers:
    ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
save_and_show(fig, "11_model_comparison")

# %% [markdown]
# **Note / Conclusion — 3.2**
#
# Test-set results (positive class = no-show):
#
# | Model | Accuracy | Sensitivity | Specificity | F1 | AUC |
# |---|---|---|---|---|---|
# | Naïve Bayes (baseline) | **0.769** | 0.178 | **0.918** | 0.237 | 0.687 |
# | Naïve Bayes (tuned) | 0.636 | 0.649 | 0.633 | 0.418 | 0.693 |
# | Random Forest | 0.718 | 0.542 | 0.763 | 0.436 | **0.744** |
# | XGBoost | 0.636 | **0.755** | 0.606 | **0.455** | 0.743 |
#
# | Criterion | Best | Worst |
# |---|---|---|
# | Accuracy | Naïve Bayes baseline (0.769) | Naïve Bayes tuned (0.6359), XGBoost almost tied (0.6360) |
# | Sensitivity | XGBoost (0.755) | Naïve Bayes baseline (0.178) |
# | Specificity | Naïve Bayes baseline (0.918) | XGBoost (0.606) |
# | F1 | XGBoost (0.455) | Naïve Bayes baseline (0.237) |
#
# * **Accuracy and specificity reward the "say attended" strategy.** The baseline Naïve Bayes
#   wins both only because it predicts "attended" for almost everyone. It is still below the
#   0.799 accuracy of always predicting "attended", and it misses 82 % of the no-shows.
# * **Sensitivity:** XGBoost catches 3 out of 4 no-shows, because `scale_pos_weight` pushes it
#   toward the minority class. The cost is the lowest specificity (more false alarms).
# * **F1** balances precision and sensitivity, so it is the fairest single number for the
#   minority class. **XGBoost is best**, then Random Forest, then the tuned Naïve Bayes.
#   The baseline Naïve Bayes is **worst**.
# * **Random Forest** is the most balanced model: second-best F1, and the best specificity and
#   accuracy among the models that actually find no-shows.
# * No single model wins every column, because each criterion rewards a different
#   threshold trade-off. The threshold-free ROC / AUC analysis below compares the models
#   themselves.

# %% [markdown]
# ### 3.3 ROC analysis and AUC
#
# The ROC curve plots **sensitivity (TPR)** against **1 − specificity (FPR)** for every possible
# decision threshold. The **AUC** is the probability that the model gives a randomly chosen
# no-show a higher risk score than a randomly chosen attended appointment:
# 0.5 = random guessing, 1.0 = perfect separation.

# %%
# All ROC curves on one plot, AUC in the legend
fig, ax = plt.subplots(figsize=(7, 6))
for name, (_, prob) in test_preds.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.3f})")
# Diagonal reference: random classifier
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random guess (AUC = 0.500)")
ax.set_xlabel("False positive rate (1 − specificity)")
ax.set_ylabel("True positive rate (sensitivity)")
ax.set_title("ROC curves — test set")
ax.legend(loc="lower right")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.01)
save_and_show(fig, "12_roc_curves")

# %%
# Rank models by AUC and map each to the usual discrimination rating
auc_table = comparison[["AUC"]].sort_values("AUC", ascending=False)
auc_table["Discrimination"] = pd.cut(
    auc_table["AUC"],
    bins=[0, 0.6, 0.7, 0.8, 0.9, 1.0],
    labels=["fail (≤0.6)", "poor (0.6-0.7)", "acceptable (0.7-0.8)", "excellent (0.8-0.9)", "outstanding (>0.9)"],
)
print(auc_table.round(3))

# %% [markdown]
# **Note / Conclusion — 3.3**
# * **Random Forest (0.744) and XGBoost (0.743)** have practically the same AUC, a difference of
#   0.001 that is well within sampling noise. Both curves lie above the Naïve Bayes curves at
#   almost every threshold, so the ensembles rank patients by no-show risk better whatever
#   threshold the clinic chooses. They show **acceptable** discrimination (0.7–0.8).
# * The two **Naïve Bayes** curves almost overlap (AUC 0.687 baseline, 0.693 tuned), which is
#   **poor** discrimination (0.6–0.7). This confirms what 2.4 showed. Tuning `priors` mostly
#   moved the operating point *along* the curve (from the low-sensitivity end to the middle)
#   and did not improve the model's ranking ability.
# * The baseline and tuned Naïve Bayes are the same model at two different thresholds. Their
#   table rows (0.178 / 0.918 vs 0.649 / 0.633) are two points on nearly the same ROC curve.
# * No model reaches *excellent* discrimination. The available features (wait time, SMS, age,
#   dates, neighbourhood, health conditions) explain only part of why people miss appointments.
#   Many causes, such as transport, work or simply forgetting, are not in the data.
#
# **Overall conclusion.**
# * **XGBoost** is the recommended model. It ties for the best AUC, has the best F1 and
#   sensitivity, and overfits much less than the Random Forest (AUC gap 0.08 vs 0.20).
#   The Random Forest is a close second and the better choice if false alarms are expensive
#   (specificity 0.763).
# * **Naïve Bayes** is fast, simple and does not overfit. However, its independence and
#   normality assumptions cap its discrimination at about 0.69 AUC, so it is the **worst** model
#   overall.
# * In practice the clinic can pick a threshold on the XGBoost ROC curve that matches its
#   costs. For example, it can choose a lower threshold if a reminder call is cheap compared
#   with an empty slot.
