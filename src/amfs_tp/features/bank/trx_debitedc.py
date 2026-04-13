from pyspark.sql.functions import col, sum as _sum, when
from amfs_tp.features.bank.trx_lag import TrxLag

class TrxDebitEdc(TrxLag):
    def create_clean(self, snapshot):
        df = self.spark.table(f"{self.base_path}.debitcard_trx_edc_cif_cleaned") \
                 .filter(col("snapshot_date") == snapshot).fillna(0)

        group_maps = {
            'luxury': ['jewelry', 'antique'], 'health': ['hospital', 'medical'],
            'vehicle': ['spbu', 'vehiclepart', 'vehicle'], 'household': ['buildingmaterial', 'household', 'furniture'],
            'daily_life': ['fastfood', 'electrical', 'telco', 'utilities', 'transportation', 'othersprod', 'miscprod', 'hardware', 'directmark', 'mini_market', 'supermarket', 'deptstore'],
            'services': ['finservices', 'specialorg', 'profservices', 'eduserv', 'othersserv', 'miscserv', 'govserv'],
            'leisure_hobby': ['fashion', 'restaurant', 'bookstores', 'hobbies', 'electronic'],
            'offus': ['offus'], 'travel': ['hotel', 'airlines']
        }

        # 1. Category Grouping
        for key, categories in group_maps.items():
            f_cols = [f"{c}_freq" for c in categories if f"{c}_freq" in df.columns]
            s_cols = [f"{c}_sv" for c in categories if f"{c}_sv" in df.columns]
            if f_cols: df = df.withColumn(f"{key}_freq", sum([col(c) for c in f_cols]))
            if s_cols: df = df.withColumn(f"{key}_sv", sum([col(c) for c in s_cols]))

        # 2. Grand Totals
        df = df.withColumn("sum_freq", sum([col(f"{k}_freq") for k in group_maps.keys() if f"{k}_freq" in df.columns])) \
               .withColumn("sum_sv", sum([col(f"{k}_sv") for k in group_maps.keys() if f"{k}_sv" in df.columns]))

        # 3. Percentage distribution
        for key in group_maps.keys():
            df = df.withColumn(f"{key}_sv_per", when(col("sum_sv") > 0, col(f"{key}_sv") / col("sum_sv")).otherwise(0.0))
        return df

    def create_raw(self, snapshot):
        months = self._get_history_list(snapshot, 6)
        joined_df = None
        for i, m in enumerate(months):
            try:
                snap_df = self.create_clean(m)
                suffix = f"_lag{i}"
                use_cols = snap_df.columns if i == 0 else ['cifno', 'sum_sv', 'sum_freq']
                snap_df = snap_df.select(*[c for c in use_cols if c in snap_df.columns])
                for c in snap_df.columns:
                    if c != 'cifno': snap_df = snap_df.withColumnRenamed(c, f"{c}{suffix}")
                joined_df = snap_df if joined_df is None else joined_df.join(snap_df, on="cifno", how="left")
            except: continue
        return joined_df

    def create(self, snapshot):
        df = self.create_raw(snapshot)
        if df is None: return

        # 4. Legacy Lag Calculations
        df = self._diff_between(df, newcol_pref='sv', usecol_pref='sum_sv', start_lag=0, end_lag=2)
        df = self._diff_between(df, newcol_pref='sv', usecol_pref='sum_sv', start_lag=2, end_lag=5)
        df = self._diff_between(df, newcol_pref='freq', usecol_pref='sum_freq', start_lag=0, end_lag=2)
        df = self._diff_between(df, newcol_pref='freq', usecol_pref='sum_freq', start_lag=2, end_lag=5)
        df = self._basic_stats(df, x='sv')
        df = self._basic_stats(df, x='freq')

        # Cleanup
        final_expr = [col("cifno")]
        for c in df.columns:
            if c.endswith("_lag0"):
                final_expr.append(col(c).alias(c.replace("_lag0", "")))
            elif any(x in c for x in ["_diff", "_lm3", "_lm6"]):
                final_expr.append(col(c))
        self._save_to_fs(df.select(*final_expr), "debit_edc", snapshot)