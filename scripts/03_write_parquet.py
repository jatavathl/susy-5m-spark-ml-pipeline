from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def main():
    project_root = Path(__file__).resolve().parents[1]
    raw_gz = project_root / "data" / "raw" / "SUSY.csv.gz"
    out_dir = project_root / "data" / "processed" / "susy_parquet"

 
    (project_root / "data" / "processed").mkdir(parents=True, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("SUSY_CSV_to_Parquet")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    col_names = ["label"] + [f"f{i}" for i in range(1, 19)]

    df = (
        spark.read
        .option("inferSchema", "true")
        .csv(str(raw_gz))
        .toDF(*col_names)
    )

   
    for c in col_names:
        df = df.withColumn(c, col(c).cast("double"))
    df = df.na.drop()


    (
        df.repartition(200, col("label"))
          .write.mode("overwrite")
          .partitionBy("label")
          .parquet(str(out_dir))
    )

    print(f"[DONE] Parquet written to: {out_dir}")
    print("[INFO] Rows:", df.count())
    spark.stop()

if __name__ == "__main__":
    main()
