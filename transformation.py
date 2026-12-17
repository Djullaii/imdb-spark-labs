from pyspark.sql import functions as f
from pyspark.sql.window import Window


def show_profile(titles, ratings):
    for name, frame, columns in (
        ("title.basics", titles, ["startYear", "endYear", "runtimeMinutes"]),
        ("title.ratings", ratings, ["averageRating", "numVotes"]),
    ):
        print(f"{name}: {len(frame.columns)} columns", flush=True)
        frame.printSchema()
        stats = [f.count("*").alias("rows")]
        for column in columns:
            stats.extend([
                f.count(column).alias(f"{column}_count"),
                f.round(f.avg(column), 3).alias(f"{column}_mean"),
                f.round(f.stddev(column), 3).alias(f"{column}_stddev"),
                f.min(column).alias(f"{column}_min"),
                f.max(column).alias(f"{column}_max"),
            ])
        frame.agg(*stats).show(vertical=True, truncate=False)


def rated_movies(titles, ratings):
    movies = titles.where((f.col("titleType") == "movie") & (f.col("isAdult") == 0))
    return movies.select("tconst", "primaryTitle", "startYear", "runtimeMinutes", "genres").join(
        ratings, "tconst"
    )


def business_answers(titles, ratings, movies):
    year = f.col("startYear")
    votes = f.col("numVotes")
    minutes = f.col("runtimeMinutes")
    ranking = [f.desc("averageRating"), f.desc("numVotes"), f.asc("tconst")]

    # IMDb зберігає кілька жанрів в одному полі. Розгортаю їх в окремі рядки.
    genres = movies.withColumn("genre", f.explode(f.split("genres", ",")))
    decade = (f.floor(year / 10) * 10).cast("int")
    by_decade = (
        movies.where(year.between(1990, 2025) & (votes >= 1000))
        .withColumn("decade", decade)
        .withColumn("rank", f.row_number().over(Window.partitionBy("decade").orderBy(*ranking)))
        .where("rank <= 5")
        .select("decade", "rank", "tconst", "primaryTitle", "startYear", "averageRating", "numVotes")
        .orderBy("decade", "rank")
    )
    by_genre = (
        genres.where(year.between(2015, 2025) & (votes >= 500))
        .withColumn("rank", f.row_number().over(Window.partitionBy("genre").orderBy(*ranking)))
        .where("rank <= 3")
        .select("genre", "rank", "tconst", "primaryTitle", "startYear", "averageRating", "numVotes")
        .orderBy("genre", "rank")
    )
    genre_volume = (
        genres.where(year.between(2015, 2025))
        .groupBy("startYear", "genre").agg(f.count("*").alias("movieCount"))
        .orderBy("startYear", f.desc("movieCount"), "genre")
    )
    genre_runtime = (
        genres.where(year.between(1990, 2025) & minutes.between(40, 300))
        .withColumn("decade", decade)
        .groupBy("decade", "genre")
        .agg(f.count("*").alias("movieCount"), f.round(f.avg(minutes), 2).alias("avgMinutes"))
        .where("movieCount >= 30")
        .orderBy("decade", f.desc("avgMinutes"), "genre")
    )
    short_films = (
        movies.where(year.between(2020, 2025) & minutes.between(40, 90) & (votes >= 100)
                     & (f.col("averageRating") >= 8))
        .select("tconst", "primaryTitle", "startYear", "runtimeMinutes", "averageRating", "numVotes")
        .orderBy(*ranking)
    )
    formats = (
        titles.where(year.between(2015, 2025) & (f.col("isAdult") == 0)
                     & f.col("titleType").isin("movie", "tvMovie", "tvSeries", "tvMiniSeries"))
        .select("tconst", "startYear", "titleType").join(ratings.where(votes >= 100), "tconst")
        .groupBy("startYear", "titleType")
        .agg(f.count("*").alias("titleCount"), f.round(f.avg("averageRating"), 3).alias("avgRating"))
        .orderBy("startYear", "titleType")
    )
    return {
        "01_top_by_decade": by_decade,
        "02_top_by_genre": by_genre,
        "03_genre_volume_by_year": genre_volume,
        "04_genre_runtime_by_decade": genre_runtime,
        "05_short_highly_rated_movies": short_films,
        "06_ratings_by_format": formats,
    }
