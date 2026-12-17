from time import perf_counter

from pyspark.ml.classification import DecisionTreeClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import DecisionTreeRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import functions as f


GENRES = (
    "Action", "Adventure", "Animation", "Biography", "Comedy", "Crime", "Documentary",
    "Drama", "Family", "Fantasy", "History", "Horror", "Music", "Mystery", "Romance",
    "Sci-Fi", "Sport", "Thriller", "War", "Western",
)


def prepare_features(movies):
    data = movies.where(
        f.col("startYear").between(1900, 2025)
        & f.col("runtimeMinutes").between(40, 300)
        & (f.col("numVotes") >= 100)
        & f.col("averageRating").between(1, 10)
        & f.col("genres").isNotNull()
    ).withColumn("genre_list", f.split("genres", ","))
    for genre in GENRES:
        data = data.withColumn(genre, f.array_contains("genre_list", genre).cast("double"))
    data = data.withColumn("high_rating", (f.col("averageRating") >= 7).cast("double"))
    assembler = VectorAssembler(inputCols=["startYear", "runtimeMinutes", *GENRES], outputCol="features")
    return assembler.transform(data).select("tconst", "features", "averageRating", "high_rating")


def compare_models(movies):
    data = prepare_features(movies)
    # Поділ за ідентифікатором відтворюється у різних запусках.
    bucket = f.pmod(f.xxhash64("tconst"), f.lit(10))
    train = data.where(bucket < 8).cache()
    test = data.where(bucket >= 8).cache()
    for name, frame in (("train", train), ("test", test)):
        print(f"Split: {name}", flush=True)
        frame.agg(f.count("*").alias("rows"), f.sum("high_rating").cast("long").alias("high_ratings")).show()

    regression = [
        LinearRegression(labelCol="averageRating", regParam=0.01, maxIter=50),
        DecisionTreeRegressor(labelCol="averageRating", maxDepth=6, seed=42),
        RandomForestRegressor(labelCol="averageRating", numTrees=25, maxDepth=7, seed=42),
    ]
    classification = [
        LogisticRegression(labelCol="high_rating", regParam=0.01, maxIter=50),
        DecisionTreeClassifier(labelCol="high_rating", maxDepth=6, seed=42),
        RandomForestClassifier(labelCol="high_rating", numTrees=25, maxDepth=7, seed=42),
    ]
    try:
        for model in regression:
            start = perf_counter()
            trained = model.fit(train)
            elapsed = perf_counter() - start
            predictions = trained.transform(test).select("averageRating", "prediction").cache()
            evaluator = RegressionEvaluator(labelCol="averageRating")
            try:
                rmse = evaluator.evaluate(predictions, {evaluator.metricName: "rmse"})
                r2 = evaluator.evaluate(predictions, {evaluator.metricName: "r2"})
                print(f"{type(model).__name__}: RMSE={rmse:.4f}, R2={r2:.4f}, fit={elapsed:.2f}s", flush=True)
            finally:
                predictions.unpersist()

        for model in classification:
            start = perf_counter()
            trained = model.fit(train)
            elapsed = perf_counter() - start
            predictions = trained.transform(test).select("high_rating", "prediction").cache()
            evaluator = MulticlassClassificationEvaluator(labelCol="high_rating", metricLabel=1.0)
            try:
                values = []
                for name, metric in (
                    ("Accuracy", "accuracy"), ("Precision", "precisionByLabel"),
                    ("Recall", "recallByLabel"), ("F1", "fMeasureByLabel"),
                ):
                    value = evaluator.evaluate(predictions, {evaluator.metricName: metric})
                    values.append(f"{name}={value:.4f}")
                print(f"{type(model).__name__}: {', '.join(values)}, fit={elapsed:.2f}s", flush=True)
                predictions.groupBy("high_rating", "prediction").count().orderBy("high_rating", "prediction").show()
            finally:
                predictions.unpersist()
    finally:
        train.unpersist()
        test.unpersist()
