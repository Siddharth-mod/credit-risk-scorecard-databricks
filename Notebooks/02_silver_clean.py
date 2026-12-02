# Databricks notebook source
from pyspark.sql import functions as F

bronze_table = "workspace.credit_risk.bronze_applications"
silver_table = "workspace.credit_risk.silver_applications"

# audit cols not needed for modelling
df = spark.table(bronze_table).drop("ingested_at", "source_file")

# COMMAND ----------

# if a column casts to double without losing values, it's numeric
exprs = []
for c in df.columns:
    exprs.append(F.count(F.col(c)).alias(c + "__raw"))
    exprs.append(F.count(F.expr(f"try_cast(`{c}` as double)")).alias(c + "__num"))

counts = df.select(exprs).collect()[0].asDict()

numeric_cols = [c for c in df.columns if counts[c + "__raw"] == counts[c + "__num"]]
cat_cols = [c for c in df.columns if c not in numeric_cols]

print("numeric:", len(numeric_cols))
print("categorical:", cat_cols)

# COMMAND ----------

df_typed = df.select([
    F.expr(f"try_cast(`{c}` as double)").alias(c) if c in numeric_cols else F.col(c)
    for c in df.columns
])

df_typed = (
    df_typed
    .withColumn("SK_ID_CURR", F.col("SK_ID_CURR").cast("int"))
    .withColumn("TARGET", F.col("TARGET").cast("int"))
)

# COMMAND ----------

# 365243 days employed is a placeholder (mostly pensioners), not real
df_clean = (
    df_typed
    .withColumn("DAYS_EMPLOYED_ANOM", (F.col("DAYS_EMPLOYED") == 365243).cast("int"))
    .withColumn("DAYS_EMPLOYED",
                F.when(F.col("DAYS_EMPLOYED") == 365243, None).otherwise(F.col("DAYS_EMPLOYED")))
    .filter(F.col("CODE_GENDER") != "XNA")
)

# COMMAND ----------

total = df_clean.count()

null_counts = df_clean.select([
    F.count(F.when(F.col(c).isNull(), 1)).alias(c) for c in df_clean.columns
]).collect()[0].asDict()

drop_cols = [c for c, n in null_counts.items() if n / total > 0.6]
print(len(drop_cols), "columns dropped:", drop_cols)

df_silver = df_clean.drop(*drop_cols)

# COMMAND ----------

dupes = df_silver.groupBy("SK_ID_CURR").count().filter("count > 1").count()
print("duplicate ids:", dupes)

(df_silver.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(silver_table))

silver = spark.table(silver_table)
print("rows:", silver.count(), "cols:", len(silver.columns))