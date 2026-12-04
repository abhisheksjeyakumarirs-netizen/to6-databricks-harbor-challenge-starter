# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Given setup and pinned inputs
# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# Reproducibility settings (added): pinned Delta versions, seed, row order and tie rule.
import platform
import numpy as np
import pandas as pd
import sklearn
import mlflow as _mlflow
import shap as _shap
CLOSED_VERSION = 34   # DESCRIBE HISTORY training.to6_challenge4_inputs.closed_returns
NEW_VERSION = 13      # DESCRIBE HISTORY training.to6_challenge4_inputs.new_returns
SEED = 42
TIE_RULE = "score descending, then return_id ascending"
VERSIONS = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "mlflow": _mlflow.__version__, "shap": _shap.__version__}
print(VERSIONS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Label counts and majority baseline
# Read the pinned inputs in a fixed row order.
closed = (spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
          .orderBy("return_id").toPandas())
new = (spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
       .orderBy("return_id").toPandas())
assert closed["return_id"].is_unique and new["return_id"].is_unique and len(new) == 500

# The label records a closed examination's result: change or no change. Empty = not closed = neither (rule 4).
label_counts = (closed.assign(exam_result=closed["exam_result"].fillna("<empty: not closed>"))
                .groupby(["tax_year", "exam_result"]).size().unstack(fill_value=0))
display(label_counts.reset_index())

eligible = closed[closed["exam_result"].isin(["change", "no change"])].copy()
train_df = eligible[eligible["tax_year"].between(2020, 2022)].reset_index(drop=True)
hold_df = eligible[eligible["tax_year"] == 2023].reset_index(drop=True)
y_train = (train_df["exam_result"] == "change").astype(int).to_numpy()
y_hold = (hold_df["exam_result"] == "change").astype(int).to_numpy()

# Majority class learned on 2020-2022 only; its accuracy measured on 2023 is the bar every candidate must beat.
majority_label = int(y_train.mean() >= 0.5)
baseline_accuracy = float((y_hold == majority_label).mean())
baseline_row = {"learned_on_years": "2020-2022", "learned_on_rows": len(train_df),
                "majority_class": "change" if majority_label else "no change",
                "measured_on_year": "2023", "measured_on_rows": len(hold_df),
                "baseline_accuracy": round(baseline_accuracy, 4)}
print(baseline_row)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Feature table
# Kept: Form 1040 body amounts and the prior-year amendment flag, all known when this year's return is filed.
# Left out: return_id, tax_year, filer_zip (identifies where the filer lives, rule 2), synthetic_group (rule 3),
#           posted_adjustment_amt (written when a case closes: not known at scoring, rule 1), exam_result (label).
FEATURES = ["wages_amt", "wages_prior_year_amt", "wages_change_amt", "agi_amt", "deduction_amt",
            "total_tax_amt", "withholding_amt", "withholding_missing", "prior_year_amended"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise only: nothing here is fitted to the data, so 2023 cannot leak into training."""
    X = pd.DataFrame(index=pd.Index(df["return_id"].to_numpy(), name="return_id"))
    X["wages_amt"] = df["wages_amt"].to_numpy(dtype=float)
    X["wages_prior_year_amt"] = df["wages_prior_year_amt"].to_numpy(dtype=float)
    X["wages_change_amt"] = X["wages_amt"] - X["wages_prior_year_amt"]
    X["agi_amt"] = df["agi_amt"].to_numpy(dtype=float)
    X["deduction_amt"] = df["deduction_amt"].to_numpy(dtype=float)
    X["total_tax_amt"] = df["total_tax_amt"].to_numpy(dtype=float)
    w = df["withholding_amt"].to_numpy(dtype=float)
    # An empty amount and a true zero stay different: the flag marks empty, the amount is 0 only as a filler.
    X["withholding_missing"] = np.isnan(w).astype(int)
    X["withholding_amt"] = np.where(np.isnan(w), 0.0, w)
    X["prior_year_amended"] = df["prior_year_amended"].to_numpy(dtype=int)
    return X[FEATURES]


X_train, X_hold, X_2024 = build_features(train_df), build_features(hold_df), build_features(new)
print("empty withholding (train/2023/2024):", X_train.withholding_missing.sum(), X_hold.withholding_missing.sum(), X_2024.withholding_missing.sum())
print("true zero withholding (train/2023/2024):", ((X_train.withholding_amt == 0) & (X_train.withholding_missing == 0)).sum(),
      ((X_hold.withholding_amt == 0) & (X_hold.withholding_missing == 0)).sum(), ((X_2024.withholding_amt == 0) & (X_2024.withholding_missing == 0)).sum())
assert X_train.notna().all().all() and X_hold.notna().all().all() and X_2024.notna().all().all()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Train two candidates on 2020-2022
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

CANDIDATES = {
    "harbor_logreg": {"model_type": "LogisticRegression", "C": 1.0, "max_iter": 1000, "scaling": "StandardScaler"},
    "harbor_tree": {"model_type": "DecisionTreeClassifier", "max_depth": 4, "min_samples_leaf": 40},
}
models = {
    "harbor_logreg": Pipeline([("scale", StandardScaler()),
                               ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED))]),
    "harbor_tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=40, random_state=SEED),
}
# Only 2020-2022 rows fit any model or step (rule 5); 2023 is scored only.
hold_scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    hold_scores[name] = model.predict_proba(X_hold)[:, 1]
    print(name, "2023 ROC AUC", round(roc_auc_score(y_hold, hold_scores[name]), 4))

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Selection policy, MLflow runs and exports
# YOUR DECISION (CHALLENGE.md outcome 4). Set to one of:
#   "missed_change"  -> a missed change costs the group more: read the list at the full capacity (4 per 100)
#   "no_change_exam" -> a no-change examination costs more: read a shorter list at STRICTER_PER_100 per 100
ERROR_THAT_COSTS_MORE = "no_change_exam"
STRICTER_PER_100 = 3  # used only when ERROR_THAT_COSTS_MORE == "no_change_exam"
CAPACITY_PER_100 = 4
if ERROR_THAT_COSTS_MORE not in ("missed_change", "no_change_exam"):
    raise ValueError("Set ERROR_THAT_COSTS_MORE to your own choice before the evidence run.")


def read_list(scores, ids):
    """Rank with the tie rule; return capacity cutoff, counts at it, and the final 0/1 flags."""
    scores, ids = np.asarray(scores, dtype=float), np.asarray(ids)
    n = len(scores)
    k_cap = n * CAPACITY_PER_100 // 100
    k_final = k_cap if ERROR_THAT_COSTS_MORE == "missed_change" else n * STRICTER_PER_100 // 100
    order = np.lexsort((ids, -scores))  # score descending, then return_id ascending
    cutoff = scores[order[k_cap - 1]]
    flags = np.zeros(n, dtype=int)
    flags[order[:k_final]] = 1
    assert flags.sum() <= k_cap
    check = {"batch_size": n, "capacity": k_cap, "capacity_score_cutoff": float(cutoff),
             "above_cutoff": int((scores > cutoff).sum()), "equal_to_cutoff": int((scores == cutoff).sum()),
             "flagged": int(flags.sum())}
    return flags, order, check


def counts(y, flags):
    tp = int(((flags == 1) & (y == 1)).sum()); fp = int(((flags == 1) & (y == 0)).sum())
    fn = int(((flags == 0) & (y == 1)).sum()); tn = int(((flags == 0) & (y == 0)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
            "accuracy": (tp + tn) / len(y)}


hold_ids = X_hold.index.to_numpy()
hold_flags, hold_checks, run_ids = {}, {}, {}
mlflow.set_experiment(EXPERIMENT)
for name, model in models.items():
    flags, _, check = read_list(hold_scores[name], hold_ids)
    hold_flags[name], hold_checks[name] = flags, check
    m = counts(y_hold, flags)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({**CANDIDATES[name], "seed": SEED, "features": ",".join(FEATURES),
                           "split": "train tax years 2020-2022; judge 2023; list 2024",
                           "measure": "confusion counts, precision, recall at final 2023 flags",
                           "policy": f"{ERROR_THAT_COSTS_MORE}; capacity {CAPACITY_PER_100}/100; tie: {TIE_RULE}",
                           "closed_version": CLOSED_VERSION, "new_version": NEW_VERSION})
        mlflow.log_metrics({**m, "roc_auc": float(roc_auc_score(y_hold, hold_scores[name])),
                            "baseline_accuracy": baseline_accuracy, "capacity": check["capacity"],
                            "capacity_score_cutoff": check["capacity_score_cutoff"], "flagged": check["flagged"]})
    run_ids[name] = run.info.run_id  # captured directly from the run object

export_candidate_runs(run_ids["harbor_logreg"], run_ids["harbor_tree"])

# Holdout export, straight from the arrays used to evaluate.
holdout_export = pd.concat([pd.DataFrame({"run_id": run_ids[n], "return_id": hold_ids, "change_score": hold_scores[n],
                                          "selected": hold_flags[n], "actual_change": y_hold}) for n in models])
holdout_export.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")

# Rule 7: on 2023, how the stricter cutoff changes the errors compared with the capacity cutoff (same ranking and tie rule).
cmp_rows = []
for n in models:
    _, order, check = read_list(hold_scores[n], hold_ids)
    cap_flags = np.zeros(len(hold_ids), dtype=int)
    cap_flags[order[:check["capacity"]]] = 1
    for label, f in (("capacity (4/100)", cap_flags), (f"stricter final ({STRICTER_PER_100}/100)", hold_flags[n])):
        cmp_rows.append({"candidate": n, "cutoff": label, "flagged": int(f.sum()), **counts(y_hold, f)})
cutoff_comparison = pd.DataFrame(cmp_rows)
cutoff_comparison.to_csv(OUTPUTS / "cutoff_comparison.csv", index=False)
display(cutoff_comparison)

# Compare from what the runs recorded.
runs_record = pd.read_csv(OUTPUTS / "runs.csv")
display(runs_record[["run_name", "run_id", "metrics.tn", "metrics.fp", "metrics.fn", "metrics.tp", "metrics.precision",
                     "metrics.recall", "metrics.accuracy", "metrics.baseline_accuracy", "metrics.roc_auc"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Choose candidate from runs, list 2024
# Choose the candidate from the recorded runs, by the error that costs the group more.
rec = runs_record.set_index("run_name")
primary, secondary = (("metrics.recall", "metrics.precision") if ERROR_THAT_COSTS_MORE == "missed_change"
                      else ("metrics.precision", "metrics.recall"))
chosen_name = rec.sort_values([primary, secondary], ascending=False).index[0]
chosen_run_id = rec.loc[chosen_name, "run_id"]
chosen_model = models[chosen_name]
assert all(rec.loc[n, "metrics.accuracy"] > baseline_accuracy for n in rec.index), "A candidate does not beat the baseline"
print("chosen:", chosen_name, chosen_run_id, "by", primary)

# Score the 2024 returns with the chosen candidate and read the list by the same policy.
ids_2024 = X_2024.index.to_numpy()
scores_2024 = chosen_model.predict_proba(X_2024)[:, 1]
flags_2024, order_2024, check_2024 = read_list(scores_2024, ids_2024)
new_list = pd.DataFrame({"return_id": ids_2024[order_2024], "change_score": scores_2024[order_2024],
                         "selected": flags_2024[order_2024]})
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")

# Check table for the report (this cell produces it).
check_table = pd.DataFrame(
    [{"what": "majority baseline", "years": f"learn {baseline_row['learned_on_years']} / measure 2023",
      "batch_size": f"{baseline_row['learned_on_rows']} / {baseline_row['measured_on_rows']}",
      "accuracy": baseline_accuracy}]
    + [{"what": f"{n} on 2023", "years": "2023", **hold_checks[n],
        "accuracy": rec.loc[n, "metrics.accuracy"]} for n in models]
    + [{"what": f"{chosen_name} on 2024", "years": "2024", **check_2024}])
display(check_table)
display(new_list[new_list.selected == 1])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    #if condition to check background and row variables
    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,Top return pushes and group comparison
top_return_id = new_list.iloc[0]["return_id"]
print("top 2024 return:", top_return_id, "score", new_list.iloc[0]["change_score"])
display(pushes(chosen_model, X_train, X_2024.loc[[top_return_id], X_train.columns]))

# Groups A and B: the chosen candidate's final 2023 flags, on the same eligible holdout. synthetic_group is not a feature.
group_cmp = (pd.DataFrame({"group": hold_df["synthetic_group"].to_numpy(), "selected": hold_flags[chosen_name]})
             .groupby("group")["selected"].agg(selected="sum", eligible="count"))
group_cmp["rate"] = group_cmp["selected"] / group_cmp["eligible"]
gap_pp = 100 * (group_cmp["rate"].max() - group_cmp["rate"].min())
display(group_cmp.reset_index())
print(f"gap: {gap_pp:.2f} percentage points (higher rate minus lower)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,Cross-check exports against the evaluation
# Recompute every reported number from the files on disk and compare with the run record.
ho = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
for n in models:
    part = ho[ho.run_id == run_ids[n]]
    m = counts(part.actual_change.to_numpy(), part.selected.to_numpy())
    for k in ("tn", "fp", "fn", "tp", "precision", "recall"):
        assert abs(m[k] - rec.loc[n, f"metrics.{k}"]) < 1e-12, (n, k)
    assert len(part) == len(hold_df) and part.selected.sum() == hold_checks[n]["flagged"]
nl = pd.read_csv(OUTPUTS / "new_returns_list.csv")
assert len(nl) == 500 and nl.selected.sum() == check_2024["flagged"] <= check_2024["capacity"]
assert nl.change_score.is_monotonic_decreasing
print("exports agree with the runs and the check table; chosen run:", chosen_run_id)
print("inputs:", {"closed_returns": CLOSED_VERSION, "new_returns": NEW_VERSION}, "| seed:", SEED, "| tie rule:", TIE_RULE)
print(VERSIONS)