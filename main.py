import argparse
import os
import sys

from pyspark.sql import SparkSession

def main():
    parser = argparse.ArgumentParser(description="Навчальний аналіз IMDb у PySpark")
    parser.add_argument("stage", choices=("setup",))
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

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
