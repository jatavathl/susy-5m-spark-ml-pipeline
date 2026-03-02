from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def build_spark(app_name: str) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName(app_name)
      
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    return spark

def main():
    project_root = Path(__file__).resolve().parents[1]
    raw_gz = project_root / "data" / "raw" / "SUSY.csv.gz"

    if not raw_gz.exists():
        raise FileNotFoundError(f"Missing dataset file: {raw_gz}")

    spark = build_spark("SUSY_Ingestion_Check")

    
    col_names = ["label"] + [f"f{i}" for i in range(1, 19)]

    df = (
        spark.read
        .option("inferSchema", "true")
        .csv(str(raw_gz))
        .toDF(*col_names)
    )


    total_rows = df.count()
    total_cols = len(df.columns)

    print(f"[INFO] Loaded: {raw_gz.name}")
    print(f"[INFO] Rows: {total_rows:,}")
    print(f"[INFO] Cols: {total_cols}")
    print("[INFO] Schema:")
    df.printSchema()

    
    null_counts = {c: df.filter(col(c).isNull()).count() for c in df.columns}
    print("[INFO] Null counts (per column):")
    for k, v in null_counts.items():
        print(f"  {k}: {v}")

   
    print("[INFO] Label distribution:")
    df.groupBy("label").count().orderBy("label").show()

    spark.stop()

if __name__ == "__main__":
    main()
