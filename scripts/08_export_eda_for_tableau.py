from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def main(sample_rows: int = 200_000):
    project_root = Path(__file__).resolve().parents[1]
    parquet_dir = project_root / "data" / "processed" / "susy_parquet"

    out_sample_dir = project_root / "data" / "tableau" / "eda_sample"
    out_stats_dir  = project_root / "data" / "tableau" / "feature_summary_stats"

    out_sample_dir.mkdir(parents=True, exist_ok=True)
    out_stats_dir.mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("SUSY_EDA_Tableau_Export")
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )

    df = spark.read.parquet(str(parquet_dir)).withColumn("label", col("label").cast("double"))
    total = df.count()

    frac = min(1.0, sample_rows / total)
    sample_df = df.sample(withReplacement=False, fraction=frac, seed=42)

  
    (sample_df.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(str(out_sample_dir)))

  
    feature_cols = ["label"] + [f"f{i}" for i in range(1, 19)]
    stats_df = df.select(*feature_cols).summary("count", "mean", "stddev", "min", "max")

    (stats_df.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(str(out_stats_dir)))

    print(f"[DONE] EDA sample exported: {out_sample_dir}")
    print(f"[DONE] Feature summary stats exported: {out_stats_dir}")

    spark.stop()

if __name__ == "__main__":
    main()
