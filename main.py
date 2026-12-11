import argparse
import os
import sys
from pathlib import Path

from pyspark.sql import SparkSession

from extraction import read_imdb, show_extraction


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Навчальний аналіз IMDb у PySpark")
    parser.add_argument("stage", choices=("setup", "extract"))
    parser.add_argument("--data-dir", type=Path, default=project.parent / "imdb-data")
    args = parser.parse_args()

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (
        SparkSession.builder.appName("IMDb Spark Project")
        .master("local[4]")
        .config("spark.sql.shuffle.partitions", "12")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        if args.stage == "setup":
            print(f"Apache Spark {spark.version}", flush=True)
            spark.sql("SELECT * FROM VALUES (1, 'IMDb'), (2, 'PySpark') AS demo(id, name)").show()
            return

        titles, ratings = read_imdb(spark, args.data_dir)
        show_extraction(titles, ratings)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
