import sys
import pathlib
import argparse
import yaml
import os
import logging

# --- Path Resolution (Handles Databricks & Local) ---
try:
    SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = pathlib.Path(os.getcwd())

REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "configs" / "main_config.yaml"
FEATURE_CONFIG_PATH = REPO_ROOT / "configs" / "feature_config.yaml"

SRC_PATH = str(REPO_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from amfs_tp.features.feature_manager import FeatureManager

def get_spark_session():
    try:
        from databricks.connect import DatabricksSession
        return DatabricksSession.builder.getOrCreate()
    except ImportError:
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate()

def run_feature_pipeline():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True, help="Snapshot date (YYYYMM)")
    args = parser.parse_args()

    # Load Configs
    with open(CONFIG_PATH, 'r') as f:
        main_cfg = yaml.safe_load(f)
    with open(FEATURE_CONFIG_PATH, 'r') as f:
        feat_cfg = yaml.safe_load(f)

    spark = get_spark_session()
    
    manager = FeatureManager(
        spark=spark,
        catalog=main_cfg['DATABRICKS']['catalog'],
        schema=main_cfg['DATABRICKS']['schema']
    )

    # Process each feature table defined in YAML
    for entry in feat_cfg['feature_tables']:
        logging.info(f"Registering features for: {entry['feature_table_name']}")
        
        manager.register_or_update(
            source_table=entry['source_table'],
            feature_table_name=entry['feature_table_name'],
            primary_keys=entry['primary_keys'],
            description=entry['description']
        )

if __name__ == "__main__":
    run_feature_pipeline()