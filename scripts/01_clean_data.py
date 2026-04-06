import sys
import pathlib
import argparse
import yaml
import os
import logging
from pyspark.sql import SparkSession

# --- Robust Path Resolution ---
try:
    SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = pathlib.Path(os.getcwd())

REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "configs" / "main_config.yaml"
CLEAN_CONFIG_PATH = REPO_ROOT / "configs" / "clean_config.yaml"

SRC_PATH = str(REPO_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from amfs_tp.cleaning.spark_cleaner import SparkDataCleaner

def get_spark_session():
    try:
        from databricks.connect import DatabricksSession
        return DatabricksSession.builder.getOrCreate()
    except ImportError:
        return SparkSession.builder.getOrCreate()

def run_pipeline():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, help="Snapshot date (YYYYMM)")
    args = parser.parse_args()
    snapshot = args.snapshot

    with open(CONFIG_PATH, 'r') as f:
        main_cfg = yaml.safe_load(f)
    with open(CLEAN_CONFIG_PATH, 'r') as f:
        clean_cfg = yaml.safe_load(f)

    spark = get_spark_session()
    cleaner = SparkDataCleaner(
        spark=spark,
        catalog=main_cfg['DATABRICKS']['catalog'], 
        schema=main_cfg['DATABRICKS']['schema'],
        id_map=main_cfg['ID_MAPPING']
    )

    for step in clean_cfg['cleaning_steps']:
        source_dir = step['data_source']
        raw_pattern = step['raw_data_filename_pattern'].format(snapshot=snapshot)
        input_path = f"{main_cfg['DATABRICKS']['raw_volume']}/data_from_{source_dir}/{snapshot}/{raw_pattern}"
        
        try:
            from pyspark.dbutils import DBUtils
            dbutils = DBUtils(spark)
            dbutils.fs.ls(input_path)
        except Exception:
            logging.warning(f"File not found: {input_path}")
            continue

        logging.info(f"Processing: {raw_pattern}")
        
        # Determine separator from config or fallback to extension-based logic
        if 'separator' in step:
            sep = step['separator']
        else:
            sep = "|" if raw_pattern.endswith('.txt') else ","
            
        df = spark.read.option("header", "true").option("sep", sep).csv(input_path)
        
        # Standardize handles ID mapping and sanitizes column names
        df = cleaner.standardize_columns(df)
        
        c_type = step['cleaning_type']
        if c_type == 'custdemo':
            df_cleaned = cleaner.clean_custdemo(df)
        elif c_type == 'trxnet':
            df_cleaned = cleaner.clean_trxnet(df)
        elif c_type == 'trxdebit_edc':
            df_cleaned = cleaner.clean_trxdebit_edc(df, snapshot)
        else:
            df_cleaned = cleaner.clean_standard(df)

        target_table_name = step['target_table']
        cleaner.save_to_silver(df_cleaned, target_table_name, snapshot)

if __name__ == "__main__":
    run_pipeline()