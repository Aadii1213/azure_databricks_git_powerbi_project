import dlt
from pyspark.sql.functions import (
    col,
    from_json,
    explode,
    from_unixtime,
    current_timestamp
)
from pyspark.sql.types import *

# =====================================================
# Configuration (DLT SAFE)
# =====================================================
catalog_name = spark.conf.get("catalog_name", "proj_dev")
schema_name = "bronze"
volume_name = "earthquake_data"

volume_path = f"/Volumes/{catalog_name}/{schema_name}/{volume_name}"
schema_location = f"{volume_path}/_schemas"

primary_key = "id"

# =====================================================
# JSON Schemas
# =====================================================
properties_schema = StructType([
    StructField("mag", StringType()),
    StructField("place", StringType()),
    StructField("time", StringType()),
    StructField("status", StringType()),
    StructField("tsunami", StringType()),
    StructField("type", StringType()),
    StructField("url", StringType()),
    StructField("detail", StringType()),
    StructField("felt", StringType()),
    StructField("cdi", StringType()),
    StructField("mmi", StringType()),
    StructField("alert", StringType()),
    StructField("sig", StringType()),
    StructField("net", StringType()),
    StructField("code", StringType()),
    StructField("ids", StringType()),
    StructField("sources", StringType()),
    StructField("types", StringType()),
    StructField("nst", StringType()),
    StructField("dmin", StringType()),
    StructField("rms", StringType()),
    StructField("gap", StringType()),
    StructField("magType", StringType()),
    StructField("title", StringType()),
])

geometry_schema = StructType([
    StructField("coordinates", ArrayType(DoubleType()))
])

feature_schema = StructType([
    StructField("id", StringType()),
    StructField("properties", properties_schema),
    StructField("geometry", geometry_schema),
])

features_schema = ArrayType(feature_schema)

# =====================================================
# Bronze View (Streaming)
# =====================================================
@dlt.view(name="earthquake_data_vw")
def earthquake_data_vw():
    df = (
        spark.readStream
        .format("cloudFiles")
        .option("cloudFiles.format", "json")
        .option("cloudFiles.schemaLocation", schema_location)
        .load(volume_path)
        .withColumn("_load_timestamp", current_timestamp())
    )

    df = df.withColumn("parsed_data", from_json(col("features"), features_schema))
    df = df.select(explode(col("parsed_data")).alias("features"), "_load_timestamp")

    df = df.select(
        "features.properties.*",
        "features.id",
        col("features.geometry.coordinates")[0].alias("longitude"),
        col("features.geometry.coordinates")[1].alias("latitude"),
        col("features.geometry.coordinates")[2].alias("depth"),
        "_load_timestamp"
    )

    df = (
        df.withColumn("time", from_unixtime(col("time") / 1000).cast("timestamp"))
        .withColumn("mag", col("mag").cast("double"))
        .withColumn("nst", col("nst").cast("double"))
        .withColumn("sig", col("sig").cast("double"))
        .withColumn("tsunami", col("tsunami").cast("double"))
        .withColumn("felt", col("felt").cast("double"))
    )

    return df

# =====================================================
# Silver Table (SCD Type 1)
# =====================================================
dlt.create_streaming_table(
    name="earthquake_data_final",
    comment="Cleaned earthquake data from USGS API"
)

dlt.apply_changes(
    target="earthquake_data_final",
    source="earthquake_data_vw",
    keys=[primary_key],
    sequence_by="_load_timestamp",
    stored_as_scd_type="1"
)
