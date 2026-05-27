# 计算 Bland-Altman proportional bias 检验 (差值 ~ 均值的线性回归) 与 Pearson r
# 输入: cls_result/scan_level_paired_data.csv
# 用于 paper Table 3 / §3.3 / Fig 4 caption 的补充统计
import os
import numpy as np
import pandas as pd
from scipy import stats

PR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(PR, 'cls_result/scan_level_paired_data.csv'))

def analyze_pair(label, x, y):
    """x, y are paired measurements (algo, manual) on same scans"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y)) & (x > 0) & (y > 0)
    x, y = x[mask], y[mask]
    n = len(x)
    diff = x - y  # algo - manual
    mean = (x + y) / 2.0
    bias = diff.mean()
    sd = diff.std(ddof=1)
    loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd
    bias_se = sd / np.sqrt(n)
    bias_ci = (bias - 1.96 * bias_se, bias + 1.96 * bias_se)
    # Pearson r
    r, p_r = stats.pearsonr(x, y)
    # Proportional bias: regress diff on mean
    slope, intercept, r_value, p_value, std_err = stats.linregress(mean, diff)
    return {
        'label': label, 'n': n, 'bias': bias, 'sd_diff': sd,
        'loa_lo': loa_lo, 'loa_hi': loa_hi,
        'bias_ci_lo': bias_ci[0], 'bias_ci_hi': bias_ci[1],
        'pearson_r': r, 'pearson_p': p_r,
        'prop_slope': slope, 'prop_intercept': intercept,
        'prop_p': p_value, 'prop_se': std_err,
    }

results = []
results.append(analyze_pair('Algorithm vs Doctor A', df['algo_height_um'], df['doctorA_height_um']))
results.append(analyze_pair('Algorithm vs Doctor B', df['algo_height_um'], df['doctorB_height_um']))
results.append(analyze_pair('Doctor A vs Doctor B', df['doctorA_height_um'], df['doctorB_height_um']))

for r in results:
    print(f"\n=== {r['label']} (n={r['n']}) ===")
    print(f"  Bias = {r['bias']:.2f} um (SD_diff = {r['sd_diff']:.2f}, 95% CI {r['bias_ci_lo']:.2f} to {r['bias_ci_hi']:.2f})")
    print(f"  LoA = {r['loa_lo']:.2f} to {r['loa_hi']:.2f}")
    print(f"  Pearson r = {r['pearson_r']:.3f} (P = {r['pearson_p']:.4f})")
    print(f"  Proportional bias regression: diff = {r['prop_slope']:+.4f} * mean {r['prop_intercept']:+.3f}")
    print(f"    slope SE = {r['prop_se']:.4f}, slope P = {r['prop_p']:.4f}")

# ============================================================
# Run command:
# python scripts/bland_altman_proportional_bias.py
# ============================================================
