from pyspark.sql.functions import col, sum as _sum, when
from amfs_tp.features.bank.trx_lag import TrxLag

class TrxOutflowPayment(TrxLag):
    def create_clean(self, snapshot):
        df = self.spark.table(f"{self.base_path}.trx_outflow_payment_purchase_cleaned") \
                 .filter(col("snapshot_date") == snapshot) \
                 .withColumnRenamed("customer_no", "cifno")

        df_pivoted = df.groupBy("cifno").pivot("transaction_type").agg(
            _sum("frek").alias("freq"), _sum("nominal").alias("amt")
        ).fillna(0)

        amt_cols = [c for c in df_pivoted.columns if "_amt" in c]
        df_pivoted = df_pivoted.withColumn("sum_purchase_amt", sum([col(c) for c in amt_cols]))

        for c in amt_cols:
            df_pivoted = df_pivoted.withColumn(f"{c}_per", when(col("sum_purchase_amt") > 0, col(c) / col("sum_purchase_amt")).otherwise(0.0))
        return df_pivoted

    def create(self, snapshot):
        months = self._get_history_list(snapshot, 6)
        joined_df = None
        for i, m in enumerate(months):
            snap_df = self.create_clean(m)
            if snap_df is None: continue
            suffix = f"_lag{i}"
            use_cols = snap_df.columns if i == 0 else ['cifno', 'sum_purchase_amt']
            snap_df = snap_df.select(*[c for c in use_cols if c in snap_df.columns])
            for c in snap_df.columns:
                if c != 'cifno': snap_df = snap_df.withColumnRenamed(c, f"{c}{suffix}")
            joined_df = snap_df if joined_df is None else joined_df.join(snap_df, on="cifno", how="left")

        df = self._diff_between(joined_df, 'purchase_amt', 'sum_purchase_amt', 0, 2)
        df = self._diff_between(df, 'purchase_amt', 'sum_purchase_amt', 2, 5)
        df = self._basic_stats(df, 'purchase_amt', sum_prefix=False)

        final_expr = [col("cifno")] + [col(c).alias(c.replace("_lag0", "")) if c.endswith("_lag0") else col(c) 
                                      for c in df.columns if "_lag" not in c or c.endswith("_lag0")]
        self._save_to_fs(df.select(*final_expr), "trx_outflow_purchase", snapshot)