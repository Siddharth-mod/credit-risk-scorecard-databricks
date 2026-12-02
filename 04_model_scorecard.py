# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# logistic regression PD model -> credit score -> risk bands -> reason codes

import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp

gold_table = "workspace.credit_risk.gold_features"
pdf = spark.table(gold_table).toPandas()

# average of the external scores that are available
pdf["EXT_SOURCE_MEAN"] = pdf[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)

print(pdf.shape)

# COMMAND ----------

num_features = [
    "CNT_CHILDREN", "REGION_RATING_CLIENT", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_SOURCE_MEAN",
    "AGE_YEARS", "YEARS_EMPLOYED", "DAYS_EMPLOYED_ANOM",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "GOODS_CREDIT_RATIO",
    "FLAG_DOCUMENT_3", "DAYS_LAST_PHONE_CHANGE", "DAYS_ID_PUBLISH",
]
cat_features = [
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE", "OCCUPATION_TYPE",
]
# note: gender deliberately left out of the model

X = pdf[num_features + cat_features]
y = pdf["TARGET"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# COMMAND ----------

# imputing + scaling happens inside the pipeline so it only learns from train data
prep = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ]), num_features),
    ("cat", Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("oh", OneHotEncoder(handle_unknown="ignore")),
    ]), cat_features),
])

model = Pipeline([
    ("prep", prep),
    ("lr", LogisticRegression(max_iter=1000)),
])

with mlflow.start_run(run_name="logreg_pd_model"):
    model.fit(X_train, y_train)

    p_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, p_test)
    gini = 2 * auc - 1
    ks = ks_2samp(p_test[y_test.values == 1], p_test[y_test.values == 0]).statistic

    mlflow.log_param("model", "logistic_regression")
    mlflow.log_param("n_features", len(num_features) + len(cat_features))
    mlflow.log_metric("test_auc", auc)
    mlflow.log_metric("test_gini", gini)
    mlflow.log_metric("test_ks", ks)
    mlflow.sklearn.log_model(model, "model")

print(f"AUC: {auc:.3f}  Gini: {gini:.3f}  KS: {ks:.3f}")

# COMMAND ----------

# scorecard scaling: 600 points = 50:1 good/bad odds, every 20 points doubles the odds
PDO = 20
BASE_SCORE = 600
BASE_ODDS = 50

factor = PDO / np.log(2)
offset = BASE_SCORE - factor * np.log(BASE_ODDS)

def pd_to_score(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return offset + factor * np.log((1 - p) / p)

pdf["PD"] = model.predict_proba(X)[:, 1]
pdf["SCORE"] = pd_to_score(pdf["PD"]).round(0)
pdf["SPLIT"] = np.where(pdf.index.isin(X_test.index), "test", "train")

# band cut-offs from train only (quintiles), A = safest
train_scores = pdf.loc[pdf["SPLIT"] == "train", "SCORE"]
edges = np.quantile(train_scores, [0.2, 0.4, 0.6, 0.8])
pdf["RISK_BAND"] = pd.cut(
    pdf["SCORE"], bins=[-np.inf, *edges, np.inf], labels=["E", "D", "C", "B", "A"]
).astype(str)

print(pdf.groupby("RISK_BAND")[["TARGET", "PD"]].mean().round(3))

# COMMAND ----------

# reason codes: for a linear model each feature's contribution = coef * (value - train average)
# top 3 positive contributions = the main reasons an applicant looks risky
def to_dense(m):
    return m.toarray() if hasattr(m, "toarray") else m

fitted_prep = model.named_steps["prep"]
coef = model.named_steps["lr"].coef_[0]
feature_names = np.array([n.split("__", 1)[1] for n in fitted_prep.get_feature_names_out()])

train_mean = to_dense(fitted_prep.transform(X_train)).mean(axis=0)
contrib = (to_dense(fitted_prep.transform(X)) - train_mean) * coef

top3 = np.argsort(-contrib, axis=1)[:, :3]
pdf["REASON_1"] = feature_names[top3[:, 0]]
pdf["REASON_2"] = feature_names[top3[:, 1]]
pdf["REASON_3"] = feature_names[top3[:, 2]]

# COMMAND ----------

# save tables for the dashboard
scored_cols = [
    "SK_ID_CURR", "TARGET", "PD", "SCORE", "RISK_BAND", "SPLIT",
    "AGE_BAND", "INCOME_BAND", "CODE_GENDER", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_CONTRACT_TYPE", "AMT_CREDIT", "AMT_INCOME_TOTAL",
    "REASON_1", "REASON_2", "REASON_3",
]
(spark.createDataFrame(pdf[scored_cols])
    .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable("workspace.credit_risk.gold_scored"))

metrics = pd.DataFrame({
    "metric": ["AUC", "Gini", "KS"],
    "value": [round(auc, 3), round(gini, 3), round(ks, 3)],
})
(spark.createDataFrame(metrics)
    .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable("workspace.credit_risk.model_metrics"))

importance = pd.DataFrame({"feature": feature_names, "coefficient": coef})
importance["abs_coefficient"] = importance["coefficient"].abs()
importance["direction"] = np.where(importance["coefficient"] > 0, "increases risk", "reduces risk")
(spark.createDataFrame(importance)
    .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
    .saveAsTable("workspace.credit_risk.feature_importance"))

print("done")