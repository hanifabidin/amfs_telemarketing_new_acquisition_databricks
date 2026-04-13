import re
from pyspark.sql.functions import col, lit, when, coalesce, trim, regexp_replace, expr
from pyspark.sql.types import StringType, DoubleType
import logging

class SparkDataCleaner:
    def __init__(self, spark, catalog, schema, id_map):
        self.spark = spark
        self.target_schema = f"{catalog}.{schema}"
        self.id_map = id_map
        self.protected_patterns = [
            'cifno', 'acct_no','accnumber','calldate', 'type', 'id', 'zipcode', 'region1', 
            'region2','region3','timezone', 'status', 'date', 'mxdt', 'mndt', 'date_tx',
            'periodp_id', 'cusno', 'branch_id', 'cuscls_id', 'cusctry_id', 'trx_month',
            'cusfam_id', 'cusgrp_id', 'cusedu_id', 'depend_id', 'gender_id', 
            'houstyp_id', 'occp_id', 'marital_id', 'year_addr', 'year_rel', 
            'year_work', 'intuser_fg', 'mbluser_fg', 'bank_fg', 'prior_fg', 
            'rsdnt_fg', 'cusaddrzip', 'locate_id', 'emptyp_id', 'empinds_id', 
            'jobtyp_id', 'date_org'
        ]

    def apply_base_cleaning(self, df):
        """Clean string artifacts. Only touches String columns to protect types."""
        for field in df.schema.fields:
            if isinstance(field.dataType, StringType):
                c = field.name
                df = df.withColumn(c, regexp_replace(col(c), r'\b00:00:00\b', ''))
                df = df.withColumn(c, when(col(c) == '(null)', None).otherwise(col(c)))
                df = df.withColumn(c, trim(col(c)))
        return df

    def standardize_names_and_ids(self, df):
        """Part 1: Sanitize names and map identifiers to 'cifno'."""
        # 1. Sanitize names
        for c in df.columns:
            clean_name = re.sub(r'[ ,;{}()\n\t=]+', '_', c.lower().strip()).strip('_')
            df = df.withColumnRenamed(c, clean_name)

        # 2. ID Mapping
        potential_ids = [c for c in df.columns if c in self.id_map or c == 'cifno']
        if potential_ids:
            df = df.withColumn('cifno', coalesce(*[col(c) for c in potential_ids]))
            other_ids = [i for i in potential_ids if i != 'cifno']
            df = df.drop(*other_ids)
        return df

    def harden_types(self, df):
        """Part 2: Cast numeric columns to Double. Use as the final step."""
        for c in df.columns:
            is_protected = c.lower() in self.protected_patterns or \
                           any(c.lower().endswith(p) for p in ['_id', '_fg', '_date'])
            if not is_protected:
                df = df.withColumn(c, expr(f"try_cast({c} as double)"))
        
        print("--- Hardened Schema Final Check ---")
        df.printSchema()
        return df

    # --- Custom Cleaning Methods ---
    def clean_custdemo(self, df):
        # Now 'cuscls_id' is guaranteed to be lowercase/sanitized
        if 'cuscls_id' in df.columns:
            df = df.filter(col('cuscls_id').isin(['cuscls_id', 'A']))
        return self.apply_base_cleaning(df)

    def clean_trxnet(self, df):
        # Now 'cifno' is guaranteed to exist
        return self.apply_base_cleaning(df).dropna(subset=['cifno'])

    def clean_trxdebit_edc(self, df, snapshot):
        if len(df.columns) > 1:
            df = df.filter(col(df.columns[1]) == snapshot)
        return self.apply_base_cleaning(df)

    def clean_standard(self, df):
        return self.apply_base_cleaning(df)

    # def save_to_silver(self, df, source_name, snapshot):
    #     table_path = f"{self.target_schema}.{source_name}_cleaned"
    #     df.withColumn("snapshot_date", lit(str(snapshot))) \
    #       .write.format("delta").mode("overwrite") \
    #       .option("replaceWhere", f"snapshot_date = '{snapshot}'") \
    #       .option("overwriteSchema", "true") \
    #       .saveAsTable(table_path)

    def save_to_silver(self, df, source_name, snapshot):
        table_path = f"{self.target_schema}.{source_name}_cleaned"
        
        # Ensure snapshot_date is a string to match your replaceWhere format
        df_to_save = df.withColumn("snapshot_date", lit(str(snapshot)))
        
        # Check if the table exists
        table_exists = self.spark.catalog.tableExists(table_path)
        
        writer = df_to_save.write.format("delta").mode("overwrite")
        
        if table_exists:
            # Only use replaceWhere if the table already exists 
            # to avoid the "ReplaceWhere on non-existent table" error
            writer = writer.option("replaceWhere", f"snapshot_date = '{snapshot}'") \
                           .option("overwriteSchema", "true")
        else:
            # First time creation: No replaceWhere needed, just write
            logging.info(f"Creating new table: {table_path}")
        
        writer.saveAsTable(table_path)