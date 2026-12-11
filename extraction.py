from pyspark.sql.types import DoubleType, IntegerType, StringType, StructType


TITLE_SCHEMA = (
    StructType()
    .add("tconst", StringType())
    .add("titleType", StringType())
    .add("primaryTitle", StringType())
    .add("originalTitle", StringType())
    .add("isAdult", IntegerType())
    .add("startYear", IntegerType())
    .add("endYear", IntegerType())
    .add("runtimeMinutes", IntegerType())
    .add("genres", StringType())
)
RATING_SCHEMA = (
    StructType()
    .add("tconst", StringType())
    .add("averageRating", DoubleType())
    .add("numVotes", IntegerType())
)


def read_imdb(spark, data_dir):
    reader = spark.read.options(header=True, sep="\t", nullValue=r"\N", quote="", enforceSchema=False)
    titles_path = (data_dir / "title.basics.tsv.gz").resolve()
    ratings_path = (data_dir / "title.ratings.tsv.gz").resolve()
    for path in (titles_path, ratings_path):
        if not path.is_file():
            raise FileNotFoundError(f"Немає файлу {path}")
    titles = reader.schema(TITLE_SCHEMA).csv(titles_path.as_posix())
    ratings = reader.schema(RATING_SCHEMA).csv(ratings_path.as_posix())
    return titles, ratings


def show_extraction(titles, ratings):
    for name, frame in (("title.basics", titles), ("title.ratings", ratings)):
        print(name, flush=True)
        frame.printSchema()
        frame.show(5, truncate=False)
    titles.join(ratings, "tconst").where("tconst = 'tt0000001'").select(
        "tconst", "primaryTitle", "averageRating", "numVotes"
    ).show()
