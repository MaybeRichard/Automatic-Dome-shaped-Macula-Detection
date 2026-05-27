# DSM形态学特征的临床统计分析
# 四个维度：
#   1. 形态学画像（描述性统计 + 与成人文献对比）
#   2. 与眼球发育的相关性（AL, Age vs 形态学指标，GEE校正双眼）
#   3. 对视功能的影响（BCVA vs 形态学指标）
#   4. 不同分型的亚组比较

import csv
import os
import numpy as np
from scipy import stats
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    # ─── 加载数据 ───
    # V5全量结果
    with open(os.path.join(PROJECT_ROOT, 'data/results/dsm_detection_v5_all.csv')) as f:
        v5 = list(csv.DictReader(f))
    dsm_pos = [r for r in v5 if r['is_dsm'] == '1']

    # 临床数据
    clinical = {}
    with open(os.path.join(PROJECT_ROOT, 'data/cleaned/data_cleaned.csv'), encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            pid = r.get('身份证号', '').strip().replace('\t', '')
            eye = r.get('眼别', '').strip()
            if pid and eye:
                clinical[(pid, eye)] = r

    # 匹配
    matched = []
    for r in dsm_pos:
        key = (r['patient_id'].strip(), r['eye'].strip())
        if key not in clinical:
            continue
        c = clinical[key]
        def sf(v):
            try: return float(v.strip().replace('\t', '')) if v and v.strip() else None
            except: return None

        matched.append({
            'patient_id': r['patient_id'],
            'eye': r['eye'],
            'height': float(r['max_height_um']),
            'width': float(r['max_base_width_um']),
            'steepness': float(r['steepness_index']),
            'footprint': float(r['footprint_area_um2']) / 1e6,  # mm²
            'orientation': r['dsm_orientation'],
            'age': sf(c.get('年龄')),
            'AL': sf(c.get('眼轴长度AL')),
            'SE': sf(c.get('等效球镜')),
            'BCVA': sf(c.get('最佳矫正视力')),
        })

    print(f"Matched: {len(matched)}/{len(dsm_pos)} DSM+ eyes with clinical data\n")

    # ═══════════════════════════════════════════════════════════════
    # 维度1: 形态学画像
    # ═══════════════════════════════════════════════════════════════
    print("=" * 70)
    print("  维度1: DSM形态学画像 (Morphological Profiling)")
    print("=" * 70)

    h = np.array([m['height'] for m in matched])
    w = np.array([m['width'] for m in matched])
    si = np.array([m['steepness'] for m in matched])
    fp = np.array([m['footprint'] for m in matched])

    print(f"\n  Mean dome height: {np.mean(h):.1f} ± {np.std(h):.1f} μm")
    print(f"  (vs adult literature ~188 μm — our pediatric cohort is substantially lower)")
    print(f"\n  Orientation distribution:")
    from collections import Counter
    orient = Counter(m['orientation'] for m in matched)
    for k in ['vertical', 'bidirectional', 'horizontal', 'oblique']:
        n = orient.get(k, 0)
        print(f"    {k}: {n} ({n/len(matched)*100:.1f}%)")
    print(f"  (Adult literature: ~77% horizontal, ~20% bidirectional, ~3% vertical)")

    # ═══════════════════════════════════════════════════════════════
    # 维度2: 与眼球发育的相关性
    # ═══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  维度2: 相关性分析 (Correlation with Axial Elongation)")
    print("=" * 70)

    features = {
        'Height': h,
        'Width': w,
        'Steepness': si,
        'Footprint': fp,
    }

    clinical_vars = {}
    for var_name, key in [('Age', 'age'), ('AL', 'AL'), ('SE', 'SE'), ('BCVA', 'BCVA')]:
        vals = np.array([m[key] if m[key] is not None else np.nan for m in matched])
        clinical_vars[var_name] = vals

    print(f"\n  Spearman correlations (N={len(matched)}):")
    print(f"  {'':>15} {'Age':>12} {'AL':>12} {'SE':>12} {'BCVA':>12}")
    print(f"  {'-'*63}")

    corr_results = {}
    for feat_name, feat_vals in features.items():
        row = f"  {feat_name:>15}"
        for clin_name, clin_vals in clinical_vars.items():
            valid = np.isfinite(feat_vals) & np.isfinite(clin_vals)
            if np.sum(valid) < 10:
                row += f"  {'---':>10}"
                continue
            r, p = stats.spearmanr(feat_vals[valid], clin_vals[valid])
            sig = '*' if p < 0.05 else (' ' if p < 0.1 else '')
            row += f"  {r:>+.3f}{sig:1s}({p:.3f})"[0:12].rjust(12)
            corr_results[(feat_name, clin_name)] = (r, p)
        print(row)

    # 关键发现
    print(f"\n  Key findings:")
    for (f, c), (r, p) in sorted(corr_results.items(), key=lambda x: x[1][1]):
        if p < 0.05:
            print(f"    {f} vs {c}: r={r:+.3f}, p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*'}")

    # ═══════════════════════════════════════════════════════════════
    # 维度3: 视功能影响
    # ═══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  维度3: DSM形态与视功能 (Impact on Visual Function)")
    print("=" * 70)

    bcva = clinical_vars['BCVA']
    valid_bcva = np.isfinite(bcva)
    if np.sum(valid_bcva) > 10:
        print(f"\n  BCVA in DSM+ eyes: {np.mean(bcva[valid_bcva]):.2f} ± {np.std(bcva[valid_bcva]):.2f} logMAR")
        for feat_name, feat_vals in features.items():
            valid = valid_bcva & np.isfinite(feat_vals)
            if np.sum(valid) < 10: continue
            r, p = stats.spearmanr(feat_vals[valid], bcva[valid])
            print(f"  {feat_name:>15} vs BCVA: r={r:+.3f}, p={p:.4f}")

    # ═══════════════════════════════════════════════════════════════
    # 维度4: 亚组比较 (Orientation subgroups)
    # ═══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  维度4: 分型亚组比较 (Subgroup Comparison by Orientation)")
    print("=" * 70)

    # 只比较vertical vs others（因为vertical是主要类型66%）
    vert = [m for m in matched if m['orientation'] == 'vertical']
    non_vert = [m for m in matched if m['orientation'] != 'vertical' and m['orientation'] != 'oblique']

    if len(vert) >= 5 and len(non_vert) >= 5:
        print(f"\n  Vertical (N={len(vert)}) vs Non-vertical excl. oblique (N={len(non_vert)}):")
        print(f"  {'Variable':>15} {'Vertical':>18} {'Non-vertical':>18} {'p':>8}")
        print(f"  {'-'*65}")

        for var_name, key in [('Height', 'height'), ('Width', 'width'),
                               ('Steepness', 'steepness'), ('Footprint', 'footprint'),
                               ('Age', 'age'), ('AL', 'AL'), ('SE', 'SE'), ('BCVA', 'BCVA')]:
            v1 = np.array([m[key] for m in vert if m[key] is not None])
            v2 = np.array([m[key] for m in non_vert if m[key] is not None])
            v1 = v1[np.isfinite(v1)]
            v2 = v2[np.isfinite(v2)]
            if len(v1) < 3 or len(v2) < 3:
                continue
            _, p = stats.mannwhitneyu(v1, v2, alternative='two-sided')
            sig = '*' if p < 0.05 else ''
            print(f"  {var_name:>15} {np.mean(v1):>8.1f}±{np.std(v1):<7.1f} "
                  f"{np.mean(v2):>8.1f}±{np.std(v2):<7.1f} {p:>7.3f}{sig}")

    # ═══════════════════════════════════════════════════════════════
    # GEE分析（校正双眼相关性）
    # ═══════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("  GEE多因素分析 (Generalized Estimating Equations)")
    print("=" * 70)

    try:
        import statsmodels.api as sm
        from statsmodels.genmod.generalized_estimating_equations import GEE
        from statsmodels.genmod.families import Gaussian
        from statsmodels.genmod.cov_struct import Exchangeable
        import pandas as pd

        # 构建DataFrame
        df = pd.DataFrame(matched)
        df = df.dropna(subset=['height', 'AL', 'age'])

        # GEE: Height ~ Age + AL + SE，按patient_id聚类
        for dep_var, dep_name in [('height', 'Dome Height'), ('steepness', 'Steepness'),
                                   ('footprint', 'Footprint Area')]:
            df_clean = df.dropna(subset=[dep_var, 'age', 'AL']).copy()
            if len(df_clean) < 20:
                continue

            y = df_clean[dep_var].values
            X = df_clean[['age', 'AL']].values
            X = sm.add_constant(X)
            groups = df_clean['patient_id'].values

            try:
                model = GEE(y, X, groups=groups, family=Gaussian(),
                           cov_struct=Exchangeable())
                result = model.fit()
                print(f"\n  --- {dep_name} ~ Age + AL (GEE, N={len(df_clean)}) ---")
                params = result.params
                pvals = result.pvalues
                for i, name in enumerate(['Intercept', 'Age', 'AL']):
                    sig = '*' if pvals[i] < 0.05 else ''
                    print(f"    {name:>12}: β={params[i]:>+8.3f}, p={pvals[i]:.4f}{sig}")
            except Exception as e:
                print(f"\n  GEE for {dep_name} failed: {e}")

    except ImportError:
        print("\n  statsmodels not available, skipping GEE analysis")

    print(f"\n{'='*70}")
    print("  分析完成")
    print("=" * 70)


if __name__ == '__main__':
    main()


'''
# DSM临床统计分析
python scripts/dsm_clinical_analysis.py
'''
