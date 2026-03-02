import time
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, LinearSVC, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator


def build_spark(app_name: str) -> SparkSession:
    return (
        SparkSession.builder
        .appName(app_name)
        .config("spark.sql.shuffle.partitions", "200")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )


def evaluate_predictions(pred_df, label_col="label", pred_col="prediction"):
    acc_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol=pred_col, metricName="accuracy"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol=pred_col, metricName="f1"
    )
    return float(acc_eval.evaluate(pred_df)), float(f1_eval.evaluate(pred_df))


def export_confusion_matrix_long(pred_df, out_dir: Path):
    cm = (
        pred_df.groupBy(col("label").cast("int").alias("actual"),
                        col("prediction").cast("int").alias("predicted"))
        .count()
        .orderBy("actual", "predicted")
    )
    cm.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out_dir))


def main():
    project_root = Path(__file__).resolve().parents[1]
    parquet_dir = project_root / "data" / "processed" / "susy_parquet"
    tableau_dir = project_root / "data" / "tableau"
    tableau_dir.mkdir(parents=True, exist_ok=True)

    spark = build_spark("SUSY_MLlib_Training_4Models")


    df = spark.read.parquet(str(parquet_dir)).withColumn("label", col("label").cast("double"))

    feature_cols = [f"f{i}" for i in range(1, 19)]


    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)

    
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)

    metrics_rows = []

    def fit_eval(model_name, estimator, export_cm=False):
        start = time.time()
        pipe = Pipeline(stages=[assembler, scaler, estimator])
        model = pipe.fit(train_df)
        preds = model.transform(test_df)
        train_time = time.time() - start

        acc, f1 = evaluate_predictions(preds)
        metrics_rows.append((model_name, f1, acc, float(train_time)))

        print(f"[RESULT] {model_name}: F1={f1:.4f}, Acc={acc:.4f}, TrainTimeSec={train_time:.2f}")

        if export_cm:
            cm_out = tableau_dir / "confusion_matrix_long"
            export_confusion_matrix_long(preds.select("label", "prediction"), cm_out)
            print(f"[DONE] Confusion matrix exported to: {cm_out}")

        return f1, model

  
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50, regParam=0.0, elasticNetParam=0.0)
    best_f1, _ = fit_eval("LogisticRegression", lr, export_cm=True)


    svm = LinearSVC(featuresCol="features", labelCol="label", maxIter=50, regParam=0.0)
    f1_svm, _ = fit_eval("LinearSVM", svm)
    best_f1 = max(best_f1, f1_svm)


    rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=10, seed=42)
    f1_rf, rf_model = fit_eval("RandomForest", rf)
    best_f1 = max(best_f1, f1_rf)

  
    gbt = GBTClassifier(featuresCol="features", labelCol="label", maxIter=50, maxDepth=5, seed=42)
    f1_gbt, _ = fit_eval("GBTClassifier", gbt)
    best_f1 = max(best_f1, f1_gbt)


    metrics_df = spark.createDataFrame(metrics_rows, ["model", "f1", "accuracy", "train_time_sec"])
    out_metrics = tableau_dir / "model_metrics"
    metrics_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out_metrics))
    print(f"[DONE] Model metrics exported to: {out_metrics}")

    
    try:
    
        rf_stage = rf_model.stages[-1]
        importances = list(rf_stage.featureImportances)
        rows = [(f"f{i}", float(importances[i-1])) for i in range(1, 19)]
        fi_df = spark.createDataFrame(rows, ["feature", "importance"]).orderBy(col("importance").desc())
        out_fi = tableau_dir / "rf_feature_importance"
        fi_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out_fi))
        print(f"[DONE] RF feature importance exported to: {out_fi}")
    except Exception as e:
        print("[WARN] Could not export RF feature importance:", e)

    spark.stop()


if __name__ == "__main__":
    main()
