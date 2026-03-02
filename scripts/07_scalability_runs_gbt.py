import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )


def main():
    project_root = Path(__file__).resolve().parents[1]
    parquet_dir = project_root / "data" / "processed" / "susy_parquet"
    out_dir = project_root / "data" / "tableau" / "scalability_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    spark = build_spark("SUSY_Scalability_Runs_GBT")

    df = spark.read.parquet(str(parquet_dir)).withColumn("label", col("label").cast("double"))
    feature_cols = [f"f{i}" for i in range(1, 19)]

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

   
    gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=42, maxIter=50, maxDepth=5, stepSize=0.1)
    pipeline = Pipeline(stages=[assembler, scaler, gbt])

    f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
    acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")

    fractions = [0.10, 0.25, 0.50, 1.00]
    results = []

    full_count = df.count()

    for frac in fractions:
       
        if frac < 1.0:
            data = df.sample(withReplacement=False, fraction=frac, seed=42)
        else:
            data = df

        rows = data.count()

        train_df, test_df = data.randomSplit([0.8, 0.2], seed=42)

        start = time.time()
        model = pipeline.fit(train_df)
        train_time = time.time() - start

        preds = model.transform(test_df)
        f1 = float(f1_eval.evaluate(preds))
        acc = float(acc_eval.evaluate(preds))

        results.append((frac, int(rows), float(train_time), f1, acc))
        print(f"[RUN] frac={frac:.2f} rows={rows:,} time={train_time:.2f}s F1={f1:.4f} Acc={acc:.4f}")

    res_df = spark.createDataFrame(results, ["data_fraction", "rows_used", "train_time_sec", "f1", "accuracy"]) \
                  .orderBy(col("data_fraction").asc())

    res_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out_dir))
    print(f"[DONE] Scalability runs exported to: {out_dir}")
    print(f"[INFO] Full dataset rows: {full_count:,}")

    spark.stop()


if __name__ == "__main__":
    main()
