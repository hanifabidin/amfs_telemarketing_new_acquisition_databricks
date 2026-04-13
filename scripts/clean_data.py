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
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate()

def run_pipeline():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, help="Snapshot date (YYYYMM)")
    args = parser.parse_args()
    snapshot = args.snapshot

    # Load configs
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
        # 1. Define File Patterns and Paths
        source_dir = step['data_source']
        raw_pattern = step['raw_data_filename_pattern'].format(snapshot=snapshot)
        raw_volume = main_cfg['DATABRICKS']['raw_volume']
        input_path = f"{raw_volume}/data_from_{source_dir}/{snapshot}/{raw_pattern}"
        
        # 2. Check if file exists
        try:
            from pyspark.dbutils import DBUtils
            dbutils = DBUtils(spark)
            dbutils.fs.ls(input_path)
        except Exception:
            logging.warning(f"File not found: {input_path}")
            continue

        logging.info(f"Processing: {raw_pattern}")
        
        # 3. Determine separator
        if 'separator' in step:
            sep = step['separator']
        else:
            sep = "|" if raw_pattern.endswith('.txt') else ","
            
        # 4. Read Raw Data (All strings)
        df = spark.read.option("header", "true").option("sep", sep).csv(input_path)
        
        # 5. STEP ONE: Base Cleanup & Name/ID Standardization
        # We clean artifacts (trim, nulls) and map IDs to 'cifno' while they are strings.
        df = cleaner.apply_base_cleaning(df)
        df = cleaner.standardize_names_and_ids(df)
        
        # 6. STEP TWO: Apply Specialized Business Cleaning
        # These methods now find 'cifno' correctly because of step 5.
        c_type = step['cleaning_type']
        if c_type == 'custdemo':
            df_cleaned = cleaner.clean_custdemo(df)
        elif c_type == 'trxnet':
            df_cleaned = cleaner.clean_trxnet(df)
        elif c_type == 'trxdebit_edc':
            df_cleaned = cleaner.clean_trxdebit_edc(df, snapshot)
        else:
            df_cleaned = cleaner.clean_standard(df)

        # 7. STEP THREE: Final Hardening (Numeric Cast)
        # This is the last step to ensure no string functions revert the types.
        should_harden = step.get('auto_harden', True)
        if should_harden:
            df_final = cleaner.harden_types(df_cleaned)
        else:
            df_final = df_cleaned

        # 8. Save to Silver
        target_table_name = step['target_table']
        logging.info(f"Successfully cleaned {target_table_name}. Saving to Silver...")
        cleaner.save_to_silver(df_final, target_table_name, snapshot)

if __name__ == "__main__":
    run_pipeline()