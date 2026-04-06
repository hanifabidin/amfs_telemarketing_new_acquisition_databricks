from pyspark.sql.functions import col, regexp_replace, trim, lit, when, coalesce

class SparkDataCleaner:
    def __init__(self, spark, catalog, schema, id_map):
        self.spark = spark
        self.target_schema = f"{catalog}.{schema}"
        self.id_map = id_map

    def standardize_columns(self, df):
        """
        Identifies all potential ID variants, coalesces them into a single 
        'cifno' column, and standardizes all other headers.
        """
        # 1. Find all columns that map to 'cifno' according to the config,
        # including any existing 'cifno' column (case-insensitive).
        potential_ids = [
            c for c in df.columns 
            if c in self.id_map or c.lower().strip() == 'cifno'
        ]
        
        if potential_ids:
            # Coalesce all identified ID variants into a single column.
            # This takes the first non-null value among the variants.
            df = df.withColumn('standardized_cifno', coalesce(*[col(c) for c in potential_ids]))
            # Drop all original variant columns to remove ambiguity.
            df = df.drop(*potential_ids)
            # Rename the resolved column to the standard 'cifno'.
            df = df.withColumnRenamed('standardized_cifno', 'cifno')
        
        # 2. Standardize all other column names to lowercase and trimmed.
        for c in df.columns:
            if c != 'cifno':
                df = df.withColumnRenamed(c, c.lower().strip())
        return df

    def apply_base_cleaning(self, df):
        """Standard cleaning: trims, removes null strings, and timestamps."""
        for c in df.columns:
            df = df.withColumn(c, regexp_replace(col(c), r'\b00:00:00\b', ''))
            df = df.withColumn(c, when(col(c) == '(null)', None).otherwise(col(c)))
            df = df.withColumn(c, trim(col(c)))
        return df

    def clean_custdemo(self, df):
        if len(df.columns) > 4:
            df = df.filter(col(df.columns[4]).isin(['cuscls_id', 'A']))
        return self.apply_base_cleaning(df)

    def clean_trxnet(self, df):
        """
        Specific cleaning for trxnet. Coalescing is now handled globally 
        by standardize_columns, so we just clean and drop nulls.
        """
        return self.apply_base_cleaning(df).dropna(subset=['cifno'])

    def clean_trxdebit_edc(self, df, snapshot):
        if len(df.columns) > 1:
            df = df.filter(col(df.columns[1]).isin(['trx_month', snapshot]))
        return self.apply_base_cleaning(df)

    def clean_standard(self, df):
        return self.apply_base_cleaning(df)

    def save_to_silver(self, df, source_name, snapshot):
        """Writes to a Delta table in Unity Catalog Silver layer."""
        table_path = f"{self.target_schema}.silver_{source_name}"
        
        # Adding snapshot_date and writing. The ambiguity is fixed before this call.
        df.withColumn("snapshot_date", lit(snapshot)) \
          .write.format("delta").mode("overwrite") \
          .option("replaceWhere", f"snapshot_date = '{snapshot}'") \
          .saveAsTable(table_path)