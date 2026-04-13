import sys
import pathlib
import argparse
import yaml
import os
import logging
import importlib

# --- 1. Path & Environment Setup ---
try:
    SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = pathlib.Path(os.getcwd())

REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "configs" / "main_config.yaml"
FEATURE_CONFIG_PATH = REPO_ROOT / "configs" / "feature_config.yaml"

# Add 'src' to system path for amfs_tp imports
SRC_PATH = str(REPO_ROOT / "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

def get_spark_session():
    """Initializes Spark session for Databricks Connect/Shared clusters."""
    try:
        from databricks.connect import DatabricksSession
        return DatabricksSession.builder.getOrCreate()
    except ImportError:
        from pyspark.sql import SparkSession
        return SparkSession.builder.getOrCreate()

def run_feature_pipeline():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Dynamic Feature Engineering Pipeline")
    parser.add_argument("--snapshot", required=True, help="Snapshot date (YYYYMM)")
    args = parser.parse_args()
    snapshot = args.snapshot

    # 2. Load Configurations
    with open(CONFIG_PATH, 'r') as f:
        main_cfg = yaml.safe_load(f)
    with open(FEATURE_CONFIG_PATH, 'r') as f:
        feat_cfg = yaml.safe_load(f)

    spark = get_spark_session()
    catalog = main_cfg['DATABRICKS']['catalog']
    schema = main_cfg['DATABRICKS']['schema']

    # 3. Dynamic Execution Engine
    logging.info(f"--- Starting Feature Engineering for Snapshot: {snapshot} ---")
    
    for item in feat_cfg['feature_modules']:
        if not item.get('enabled', False):
            logging.info(f"Skipping disabled module: {item['class']}")
            continue

        module_path = item['module']
        class_name = item['class']
        methods_to_run = item['methods']

        logging.info(f"Instantiating {class_name} from {module_path}")
        
        try:
            # Dynamically import the specific feature module
            module = importlib.import_module(module_path)
            FeatureClass = getattr(module, class_name)
            
            # Instantiate the class (e.g., Balance, TrxNet, etc.)
            feature_instance = FeatureClass(spark, catalog, schema)
            
            # Call each method defined in the YAML sequentially
            for method_name in methods_to_run:
                if hasattr(feature_instance, method_name):
                    logging.info(f"  Executing method: {method_name}")
                    method = getattr(feature_instance, method_name)
                    method(snapshot)
                else:
                    logging.warning(f"  Method {method_name} not found in class {class_name}")
                    
        except Exception as e:
            logging.error(f"Critical error in module {class_name}: {str(e)}")
            raise e

    logging.info("--- Feature Engineering Pipeline Completed Successfully ---")

if __name__ == "__main__":
    run_feature_pipeline()