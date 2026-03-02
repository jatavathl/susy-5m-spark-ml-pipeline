import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def main():
    project_root = Path(__file__).resolve().parents[1]
    parquet_dir = project_root / "data" / "processed" / "susy_parquet"
    out_dir = project_root / "data" / "tableau" / "gbt_tuning_results"

    spark = (
        SparkSession.builder
        .appName("SUSY_GBT_CrossValidator")
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )

    df = spark.read.parquet(str(parquet_dir)).withColumn("label", col("label").cast("double"))
    feature_cols = [f"f{i}" for i in range(1, 19)]

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

    gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=42)

    pipeline = Pipeline(stages=[assembler, scaler, gbt])

    evaluator = MulticlassClassificationEvaluator(
        labelCol="label", predictionCol="prediction", metricName="f1"
    )

  
    paramGrid = (
        ParamGridBuilder()
        .addGrid(gbt.maxDepth, [3, 5])
        .addGrid(gbt.maxIter, [30, 50])
        .addGrid(gbt.stepSize, [0.05, 0.1])
        .build()
    )

 
    cv = CrossValidator(
        estimator=pipeline,
        estimatorParamMaps=paramGrid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=2,
        seed=42
    )

    start = time.time()
    cv_model = cv.fit(train_df)
    tuning_time = time.time() - start

    best_model = cv_model.bestModel
    preds = best_model.transform(test_df)
    f1 = evaluator.evaluate(preds)

    acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
    acc = acc_eval.evaluate(preds)

    print(f"[BEST] GBT tuned: F1={f1:.4f}, Acc={acc:.4f}, TuningTimeSec={tuning_time:.2f}")

  
    rows = []
    for params, metric in zip(cv_model.getEstimatorParamMaps(), cv_model.avgMetrics):
        rows.append((
            float(metric),
            int(params[gbt.maxDepth]),
            int(params[gbt.maxIter]),
            float(params[gbt.stepSize])
        ))

    res_df = spark.createDataFrame(rows, ["mean_f1_cv", "maxDepth", "maxIter", "stepSize"]) \
                 .orderBy(col("mean_f1_cv").desc())

    out_dir.mkdir(parents=True, exist_ok=True)
    res_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out_dir))
    print(f"[DONE] Tuning results exported to: {out_dir}")


    best_path = project_root / "models" / "gbt_best_cv"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    best_model.write().overwrite().save(str(best_path))
    print(f"[DONE] Best model saved to: {best_path}")

    spark.stop()


if __name__ == "__main__":
    main()
