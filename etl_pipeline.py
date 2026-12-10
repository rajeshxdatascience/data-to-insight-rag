import os
import sys
import glob

# Find exact Temurin / OpenJDK folder on Windows
jdk_candidates = glob.glob(r"C:\Program Files\Eclipse Adoptium\jdk-*") + glob.glob(r"C:\Program Files\Java\jdk-*")
if jdk_candidates:
    os.environ["JAVA_HOME"] = sorted(jdk_candidates)[-1]
    os.environ["PATH"] = os.path.join(os.environ["JAVA_HOME"], "bin") + os.pathsep + os.environ["PATH"]

# Set Hadoop home for Windows before starting Spark
os.environ["HADOOP_HOME"] = os.path.abspath("hadoop")
os.environ["PATH"] = os.path.abspath("hadoop/bin") + os.pathsep + os.environ["PATH"]
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import duckdb
import pandas as pd
import great_expectations as gx
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from delta import configure_spark_with_delta_pip

def main():
    print("1. Initializing Spark Session with Delta Lake...")
    builder = (
        SparkSession.builder.appName("NYC_Taxi_Lakehouse_ETL")
        .master("local[*]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
        .config("spark.driver.memory", "2g")
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # 2. Load & Clean Raw Data
    print("2. Loading and cleaning raw NYC Taxi data...")
    raw_df = spark.read.parquet("data/yellow_tripdata_2024-01.parquet")

    clean_df = (
        raw_df.select(
            "tpep_pickup_datetime",
            "tpep_dropoff_datetime",
            "passenger_count",
            "trip_distance",
            "PULocationID",
            "DOLocationID",
            "fare_amount",
            "tip_amount",
            "total_amount",
        )
        .filter(
            (F.col("fare_amount") > 0)
            & (F.col("fare_amount") < 500)
            & (F.col("trip_distance") > 0)
            & (F.col("trip_distance") < 100)
            & (F.col("PULocationID").isNotNull())
            & (F.col("passenger_count") > 0)
        )
        .withColumn("pickup_date", F.to_date("tpep_pickup_datetime"))
        .filter((F.col("pickup_date") >= "2024-01-01") & (F.col("pickup_date") <= "2024-01-31"))
        .limit(50000)
    )

    # 3. Great Expectations Data Quality Checks (GX 1.x API)
    print("3. Running Great Expectations data quality validation...")
    sample_pdf = clean_df.limit(5000).toPandas()

    context = gx.get_context(mode="ephemeral")
    data_source = context.data_sources.add_pandas("nyc_taxi_source")
    data_asset = data_source.add_dataframe_asset(name="taxi_clean_df")
    batch_definition = data_asset.add_batch_definition_whole_dataframe("batch_def")
    batch = batch_definition.get_batch(batch_parameters={"dataframe": sample_pdf})

    # Test 1: Non-null check
    test_non_null = batch.validate(gx.expectations.ExpectColumnValuesToNotBeNull(column="fare_amount"))
    # Test 2: Valid range check
    test_range = batch.validate(
        gx.expectations.ExpectColumnValuesToBeBetween(column="fare_amount", min_value=0.01, max_value=500)
    )
    # Test 3: Schema check
    expected_cols = [
        "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count",
        "trip_distance", "PULocationID", "DOLocationID",
        "fare_amount", "tip_amount", "total_amount", "pickup_date"
    ]
    test_schema = batch.validate(
        gx.expectations.ExpectTableColumnsToMatchOrderedList(column_list=expected_cols)
    )

    print(f"   - Test 1 (Non-null fare_amount): {'PASSED' if test_non_null.success else 'FAILED'}")
    print(f"   - Test 2 (Valid range fare_amount): {'PASSED' if test_range.success else 'FAILED'}")
    print(f"   - Test 3 (Schema validation): {'PASSED' if test_schema.success else 'FAILED'}")

    assert test_non_null.success and test_range.success and test_schema.success, "Data Quality Checks Failed!"

    # 4. Write Silver Table in Delta Format (Partitioned by pickup_date)
    silver_path = os.path.abspath("delta/silver_trips")
    print(f"4. Saving Silver Delta table partitioned by pickup_date at {silver_path}...")
    (
        clean_df.write.format("delta")
        .mode("overwrite")
        .partitionBy("pickup_date")
        .save(silver_path)
    )

    # 5. Create Gold KPI Table in Delta Format
    gold_path = os.path.abspath("delta/gold_kpis")
    print(f"5. Aggregating Gold KPI table at {gold_path}...")
    gold_df = (
        clean_df.groupBy("PULocationID", "pickup_date")
        .agg(
            F.count("*").alias("total_trips"),
            F.round(F.avg("fare_amount"), 2).alias("avg_fare"),
            F.round(F.avg("trip_distance"), 2).alias("avg_distance_miles"),
            F.round(F.avg("tip_amount"), 2).alias("avg_tip"),
            F.round(F.sum("total_amount"), 2).alias("total_revenue"),
        )
        .orderBy(F.desc("total_trips"))
    )

    gold_df.write.format("delta").mode("overwrite").save(gold_path)

    # Export snapshot of Gold for fast DuckDB / Vector indexing
    os.makedirs("data/gold_export", exist_ok=True)
    gold_pdf = gold_df.toPandas().reset_index(drop=True)
    gold_pdf["row_id"] = gold_pdf.index + 1
    gold_pdf.to_parquet("data/gold_export/gold_kpis.parquet", index=False)

    spark.stop()

    # 6. Verify Gold Table using DuckDB SQL Engine
    print("\n6. Querying Gold Layer with DuckDB SQL:")
    con = duckdb.connect()
    query_result = con.execute("""
        SELECT 
            PULocationID AS zone_id,
            SUM(total_trips) AS trips,
            ROUND(AVG(avg_fare), 2) AS overall_avg_fare,
            ROUND(SUM(total_revenue), 2) AS zone_revenue
        FROM 'data/gold_export/gold_kpis.parquet'
        GROUP BY PULocationID
        ORDER BY trips DESC
        LIMIT 5
    """).df()
    print(query_result.to_string(index=False))
    print("\nDay 1 ETL & DuckDB verification completed successfully!")

if __name__ == "__main__":
    main()