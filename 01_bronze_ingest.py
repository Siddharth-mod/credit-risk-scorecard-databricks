# Databricks notebook source
from pyspark.sql import functions as F

# paths
raw_path = "/Volumes/workspace/credit_risk/raw/application_train.csv"
bronze_table = "workspace.credit_risk.bronze_applications"

# COMMAND ----------

df_raw = (
    spark.read
    .option("header", True)
    .option("inferSchema", False)
    .csv(raw_path)
)

print(len(df_raw.columns))

# COMMAND ----------

df_bronze = (
    df_raw
    .withColumn("ingested_at", F.current_timestamp())
    .withColumn("source_file", F.lit(raw_path))
)

# COMMAND ----------

df_bronze.write.format("delta").mode("overwrite").saveAsTable(bronze_table)

# COMMAND ----------

bronze = spark.table(bronze_table)

print("rows:", bronze.count())
print("cols:", len(bronze.columns))

# default rate (TARGET is string in bronze so cast it)
bronze.select(F.avg(F.col("TARGET").cast("int")).alias("default_rate")).show()

display(bronze.groupBy("TARGET").count())