import logging
from pyspark.sql.functions import col, lit, when, coalesce, greatest, least
from amfs_tp.features.bank.balance import Balance

class TrxLag(Balance):
    def _get_legacy_map(self, snapshot):
        """Maps lag indices to legacy postfixes (lm, lm2, etc.)"""
        months = self._get_history_list(snapshot, 6)
        # i=0 -> lm, i=1 -> lm2, ..., i=5 -> lm6
        return {f"lag{i}": ('lm' if i == 0 else f'lm{i+1}') for i in range(6)}

    def _diff_between(self, df, newcol_pref, usecol_pref, start_lag, end_lag):
        if df is None: return None
        l_map = {0: 'lm', 1: 'lm2', 2: 'lm3', 3: 'lm4', 4: 'lm5', 5: 'lm6'}
        new_col = f"{newcol_pref}_{l_map[start_lag]}_{l_map[end_lag]}_diff"
        
        # Logic matches legacy exactly
        c_recent = col(f"{usecol_pref}_lag{start_lag}")
        c_past = col(f"{usecol_pref}_lag{end_lag}")
        return df.withColumn(new_col, when(c_past > 0, (c_recent - c_past) / c_past).otherwise(0.0))

    def _basic_stats(self, df, x, sum_prefix=True):
        """Legacy logic: max_{x}_lm3, mean_{x}_lm6, etc."""
        if df is None: return None
        pref = f"sum_{x}_" if sum_prefix else f"{x}_"

        for window_size in [3, 6]:
            tag = f"lm{window_size}"
            cols = [col(f"{x}_lag{i}").cast("double") for i in range(window_size) if f"{x}_lag{i}" in df.columns]
            
            if len(cols) > 0:
                # Max/Min
                if len(cols) > 1:
                    df = df.withColumn(f"max_{x}_{tag}", greatest(*cols)) \
                           .withColumn(f"min_{x}_{tag}", least(*cols))
                else:
                    df = df.withColumn(f"max_{x}_{tag}", cols[0]) \
                           .withColumn(f"min_{x}_{tag}", cols[0])
                
                # Mean
                sum_expr = sum([coalesce(c, lit(0)) for c in cols])
                count_expr = sum([when(c.isNotNull(), 1).otherwise(0) for c in cols])
                df = df.withColumn(f"mean_{x}_{tag}", sum_expr / when(count_expr == 0, 1).otherwise(count_expr))
                       
        return df