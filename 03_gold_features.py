# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# gold layer - business features + segments for the dashboard

from pyspark.sql import functions as F

silver_table = "workspace.credit_risk.silver_applications"
gold_table = "workspace.credit_risk.gold_features"

df = spark.table(silver_table)

# COMMAND ----------

# DAYS_* columns are negative (days before application) so flip the sign
df_feat = (
    df
    .withColumn("AGE_YEARS", F.round(-F.col("DAYS_BIRTH") / 365, 1))
    .withColumn("YEARS_EMPLOYED", F.round(-F.col("DAYS_EMPLOYED") / 365, 1))
    # affordability ratios
    .withColumn("CREDIT_INCOME_RATIO", F.col("AMT_CREDIT") / F.col("AMT_INCOME_TOTAL"))
    .withColumn("ANNUITY_INCOME_RATIO", F.col("AMT_ANNUITY") / F.col("AMT_INCOME_TOTAL"))  # basically debt-to-income
    .withColumn("CREDIT_TERM", F.col("AMT_ANNUITY") / F.col("AMT_CREDIT"))
    .withColumn("GOODS_CREDIT_RATIO", F.col("AMT_GOODS_PRICE") / F.col("AMT_CREDIT"))
)

# COMMAND ----------

# segments for reporting
df_feat = (
    df_feat
    .withColumn("AGE_BAND",
        F.when(F.col("AGE_YEARS") < 25, "18-24")
         .when(F.col("AGE_YEARS") < 35, "25-34")
         .when(F.col("AGE_YEARS") < 45, "35-44")
         .when(F.col("AGE_YEARS") < 55, "45-54")
         .otherwise("55+"))
    .withColumn("INCOME_BAND",
        F.when(F.col("AMT_INCOME_TOTAL") < 100000, "1. <100K")
         .when(F.col("AMT_INCOME_TOTAL") < 200000, "2. 100-200K")
         .when(F.col("AMT_INCOME_TOTAL") < 300000, "3. 200-300K")
         .otherwise("4. 300K+"))
)

# COMMAND ----------

keep_cols = [
    "SK_ID_CURR", "TARGET",
    # segments (CODE_GENDER kept for fairness check only, NOT used in the model)
    "AGE_BAND", "INCOME_BAND", "CODE_GENDER",
    # applicant profile
    "NAME_CONTRACT_TYPE", "FLAG_OWN_CAR", "FLAG_OWN_REALTY", "CNT_CHILDREN",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
    "NAME_HOUSING_TYPE", "OCCUPATION_TYPE", "REGION_RATING_CLIENT",
    # money
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
    # external credit scores
    "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3",
    # engineered
    "AGE_YEARS", "YEARS_EMPLOYED", "DAYS_EMPLOYED_ANOM",
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_TERM", "GOODS_CREDIT_RATIO",
    "FLAG_DOCUMENT_3", "DAYS_LAST_PHONE_CHANGE", "DAYS_ID_PUBLISH",
]

df_gold = df_feat.select(keep_cols)

(df_gold.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(gold_table))

gold = spark.table(gold_table)
print("rows:", gold.count(), "cols:", len(gold.columns))
display(gold.limit(5))