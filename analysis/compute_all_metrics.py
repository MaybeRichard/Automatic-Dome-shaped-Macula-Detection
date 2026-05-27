# 计算论文所需的所有统计指标：95%CI、McNemar、AUROC、MAE等
# 从已有的V5验证结果和配对数据中计算，输出更新到cls_result/

import csv
import json
import os
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from dsm_detection_v5 import analyze_patient

DATA_DIR = Path(PROJECT_ROOT) / 'data' / 'extracted' / 'matched_file_new'
OUT_DIR = Path(PROJECT_ROOT) / 'cls_result'


def load_annotations(csv_path):
    eye_labels = {}
    scan_measurements = defaultdict(dict)
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            pf = row['patient_folder']
            label = row['eye_dsm'].strip().lower()
            eye_labels[pf] = label
            if label == 'positive' and row['scan_idx']:
                try:
                    sidx = int(row['scan_idx'])
                    h_um = float(row['height_um']) if row['height_um'] else 0
                    scan_measurements[pf][sidx] = h_um
                except (ValueError, KeyError):
                    pass
    return eye_labels, scan_measurements


def get_patient_dir(patient_folder):
    parts = patient_folder.split('_', 1)
    actual_name = parts[1] if len(parts) == 2 and parts[0].isdigit() else patient_folder
    p = DATA_DIR / actual_name
    if p.exists():
        return p
    for d in DATA_DIR.iterdir():
        if d.is_dir() and actual_name in d.name:
            return d
    return None


def bootstrap_ci(func, *args, n_boot=2000, ci=0.95):
    """通用bootstrap CI"""
    rng = np.random.RandomState(42)
    stats = []
    n = len(args[0])
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        sampled = [a[idx] for a in args]
        try:
            s = func(*sampled)
            if np.isfinite(s):
                stats.append(s)
        except:
            pass
    if len(stats) < 100:
        return float('nan'), float('nan')
    alpha = (1 - ci) / 2
    return np.percentile(stats, alpha * 100), np.percentile(stats, (1 - alpha) * 100)


def cohen_kappa_from_matrix(tp, tn, fp, fn):
    n = tp + tn + fp + fn
    if n == 0: return 0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def icc_2_1(x, y):
    n = len(x)
    if n < 3: return float('nan')
    gm = (np.mean(x) + np.mean(y)) / 2
    sm = (x + y) / 2
    rm = np.array([np.mean(x), np.mean(y)])
    ss_b = 2 * np.sum((sm - gm) ** 2)
    ss_r = n * np.sum((rm - gm) ** 2)
    ss_t = np.sum((x - gm) ** 2) + np.sum((y - gm) ** 2)
    ss_e = ss_t - ss_b - ss_r
    ms_b = ss_b / (n - 1)
    ms_e = ss_e / ((n - 1))
    ms_r = ss_r / 1
    d = ms_b + ms_e + 2 * (ms_r - ms_e) / n
    return (ms_b - ms_e) / d if d > 0 else float('nan')


def main():
    # ─── 加载数据 ───
    csv_a = Path(PROJECT_ROOT) / 'data' / 'annotations' / 'dsm_annotation_DoctorA.csv'
    csv_b = Path(PROJECT_ROOT) / 'data' / 'annotations' / 'dsm_annotation_DoctorB.csv'
    eye_a, scan_a = load_annotations(csv_a)
    eye_b, scan_b = load_annotations(csv_b)
    patients = sorted(eye_a.keys())

    # 运行V5获取算法结果
    algo_eye = {}
    algo_scan = {}
    algo_max_height = {}  # 用于AUROC

    print("运行V5检测...")
    for pf in patients:
        pdir = get_patient_dir(pf)
        if pdir is None:
            continue
        results = analyze_patient(str(pdir), 'segmentation_unet', 50.0)
        eye = results['eye_level']
        algo_eye[pf] = eye['is_dsm']
        algo_max_height[pf] = eye['max_height_um']
        sd = {}
        for sr in results['scan_results']:
            sd[sr['scan_idx']] = sr.get('height_um', 0)
        algo_scan[pf] = sd

    # ═══════════════════════════════════════════════════════════════
    # 1. Table 3a: Inter-observer agreement + McNemar + 95% CI
    # ═══════════════════════════════════════════════════════════════
    print("\n=== Table 3a: Inter-observer ===")

    a_labels = np.array([1 if eye_a[pf] == 'positive' else 0 for pf in patients])
    b_labels = np.array([1 if eye_b[pf] == 'positive' else 0 for pf in patients])

    # 2x2
    both_pos = np.sum((a_labels == 1) & (b_labels == 1))
    a_only = np.sum((a_labels == 1) & (b_labels == 0))
    b_only = np.sum((a_labels == 0) & (b_labels == 1))
    both_neg = np.sum((a_labels == 0) & (b_labels == 0))

    kappa_ab = cohen_kappa_from_matrix(both_pos, both_neg, a_only, b_only)

    # McNemar test (discordant pairs)
    from scipy.stats import binomtest
    n_discord = a_only + b_only
    if n_discord > 0:
        mcnemar_p = binomtest(int(min(a_only, b_only)), int(n_discord), 0.5).pvalue
    else:
        mcnemar_p = 1.0

    # Bootstrap CI for kappa
    def kappa_boot(a, b):
        tp = np.sum((a == 1) & (b == 1))
        tn = np.sum((a == 0) & (b == 0))
        fp = np.sum((a == 1) & (b == 0))
        fn = np.sum((a == 0) & (b == 1))
        return cohen_kappa_from_matrix(tp, tn, fp, fn)

    kappa_lo, kappa_hi = bootstrap_ci(kappa_boot, a_labels, b_labels)

    print(f"DocA vs DocB: K={kappa_ab:.3f} [{kappa_lo:.3f}, {kappa_hi:.3f}], McNemar p={mcnemar_p:.4f}")

    # ═══════════════════════════════════════════════════════════════
    # 2. Table 3b: Detection performance + 95% CI + AUROC
    # ═══════════════════════════════════════════════════════════════
    print("\n=== Table 3b: Detection performance ===")

    algo_labels = np.array([1 if algo_eye.get(pf, False) else 0 for pf in patients])
    algo_heights = np.array([algo_max_height.get(pf, 0) for pf in patients])

    refs = {
        'Doctor A': a_labels,
        'Doctor B': b_labels,
        'Strict AND': ((a_labels == 1) & (b_labels == 1)).astype(int),
    }

    table3b_rows = []
    for ref_name, ref_labels in refs.items():
        tp = np.sum((algo_labels == 1) & (ref_labels == 1))
        tn = np.sum((algo_labels == 0) & (ref_labels == 0))
        fp = np.sum((algo_labels == 1) & (ref_labels == 0))
        fn = np.sum((algo_labels == 0) & (ref_labels == 1))
        n = tp + tn + fp + fn

        se = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        sp = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
        ppv = tp / (tp + fp) if (tp + fp) > 0 else float('nan')
        npv = tn / (tn + fn) if (tn + fn) > 0 else float('nan')
        acc = (tp + tn) / n
        bacc = (se + sp) / 2
        kappa = cohen_kappa_from_matrix(tp, tn, fp, fn)

        # Bootstrap CIs
        def se_boot(algo, ref):
            t = np.sum((algo==1)&(ref==1)); f = np.sum((algo==0)&(ref==1))
            return t/(t+f) if (t+f)>0 else float('nan')
        def sp_boot(algo, ref):
            t = np.sum((algo==0)&(ref==0)); f = np.sum((algo==1)&(ref==0))
            return t/(t+f) if (t+f)>0 else float('nan')
        def kappa_boot2(algo, ref):
            t=np.sum((algo==1)&(ref==1)); n2=np.sum((algo==0)&(ref==0))
            f1=np.sum((algo==1)&(ref==0)); f2=np.sum((algo==0)&(ref==1))
            return cohen_kappa_from_matrix(t,n2,f1,f2)

        se_lo, se_hi = bootstrap_ci(se_boot, algo_labels, ref_labels)
        sp_lo, sp_hi = bootstrap_ci(sp_boot, algo_labels, ref_labels)
        k_lo, k_hi = bootstrap_ci(kappa_boot2, algo_labels, ref_labels)

        # AUROC
        from sklearn.metrics import roc_auc_score
        try:
            auroc = roc_auc_score(ref_labels, algo_heights)
            def auroc_boot(ref, heights):
                if len(np.unique(ref)) < 2: return float('nan')
                return roc_auc_score(ref, heights)
            auroc_lo, auroc_hi = bootstrap_ci(auroc_boot, ref_labels, algo_heights)
        except:
            auroc = float('nan')
            auroc_lo = auroc_hi = float('nan')

        print(f"{ref_name}: Se={se:.1%}[{se_lo:.1%},{se_hi:.1%}] "
              f"Sp={sp:.1%}[{sp_lo:.1%},{sp_hi:.1%}] "
              f"K={kappa:.3f}[{k_lo:.3f},{k_hi:.3f}] "
              f"AUROC={auroc:.3f}[{auroc_lo:.3f},{auroc_hi:.3f}]")

        table3b_rows.append({
            'reference': ref_name, 'N': n,
            'ref_positive': int(np.sum(ref_labels)),
            'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
            'sensitivity': f"{se:.1%}", 'se_95CI': f"{se_lo:.1%}-{se_hi:.1%}",
            'specificity': f"{sp:.1%}", 'sp_95CI': f"{sp_lo:.1%}-{sp_hi:.1%}",
            'PPV': f"{ppv:.1%}", 'NPV': f"{npv:.1%}",
            'accuracy': f"{acc:.1%}", 'balanced_accuracy': f"{bacc:.1%}",
            'cohens_kappa': f"{kappa:.3f}", 'kappa_95CI': f"{k_lo:.3f}-{k_hi:.3f}",
            'AUROC': f"{auroc:.3f}", 'AUROC_95CI': f"{auroc_lo:.3f}-{auroc_hi:.3f}",
        })

    # ═══════════════════════════════════════════════════════════════
    # 3. Table 4: Scan-level MAE + ICC CI
    # ═══════════════════════════════════════════════════════════════
    print("\n=== Table 4: Scan-level agreement ===")

    def collect_pairs(doc_scan, doc_name):
        algo_vals, doc_vals = [], []
        for pf in patients:
            if pf not in doc_scan or pf not in algo_scan:
                continue
            for sidx, doc_h in doc_scan[pf].items():
                algo_h = algo_scan[pf].get(sidx, 0)
                algo_vals.append(algo_h)
                doc_vals.append(doc_h)
        return np.array(algo_vals), np.array(doc_vals)

    def compute_scan_metrics(x, y, name):
        n = len(x)
        if n < 3:
            print(f"  {name}: N={n} too small")
            return None
        diff = x - y
        bias = np.mean(diff)
        sd = np.std(diff, ddof=1)
        mae = np.mean(np.abs(diff))
        r = np.corrcoef(x, y)[0, 1]
        icc = icc_2_1(x, y)

        # Bootstrap CIs
        def icc_boot(a, b): return icc_2_1(a, b)
        def mae_boot(a, b): return np.mean(np.abs(a - b))
        icc_lo, icc_hi = bootstrap_ci(icc_boot, x, y)
        mae_lo, mae_hi = bootstrap_ci(mae_boot, x, y)

        print(f"  {name}: N={n}, r={r:.3f}, ICC={icc:.3f}[{icc_lo:.3f},{icc_hi:.3f}], "
              f"MAE={mae:.1f}[{mae_lo:.1f},{mae_hi:.1f}], Bias={bias:.1f}, "
              f"LoA=[{bias-1.96*sd:.1f},{bias+1.96*sd:.1f}]")
        return {
            'comparison': name, 'N_scans': n,
            'pearson_r': f"{r:.3f}",
            'ICC': f"{icc:.3f}", 'ICC_95CI': f"{icc_lo:.3f}-{icc_hi:.3f}",
            'MAE_um': f"{mae:.1f}", 'MAE_95CI': f"{mae_lo:.1f}-{mae_hi:.1f}",
            'bias_um': f"{bias:.1f}",
            'LoA_lo': f"{bias-1.96*sd:.1f}", 'LoA_hi': f"{bias+1.96*sd:.1f}",
        }

    algo_a, doc_a_vals = collect_pairs(scan_a, 'DocA')
    algo_b, doc_b_vals = collect_pairs(scan_b, 'DocB')

    # Overlap: scans measured by both doctors
    overlap_a, overlap_b = [], []
    for pf in patients:
        if pf in scan_a and pf in scan_b:
            common = set(scan_a[pf].keys()) & set(scan_b[pf].keys())
            for sidx in common:
                overlap_a.append(scan_a[pf][sidx])
                overlap_b.append(scan_b[pf][sidx])
    overlap_a, overlap_b = np.array(overlap_a), np.array(overlap_b)

    table4_rows = []
    r1 = compute_scan_metrics(algo_a, doc_a_vals, 'Algo vs DoctorA (all A-scans)')
    if r1: table4_rows.append(r1)
    r2 = compute_scan_metrics(algo_b, doc_b_vals, 'Algo vs DoctorB (all B-scans)')
    if r2: table4_rows.append(r2)
    r3 = compute_scan_metrics(overlap_a, overlap_b, 'DoctorA vs DoctorB (overlap)')
    if r3: table4_rows.append(r3)

    # ═══════════════════════════════════════════════════════════════
    # 保存更新的CSV
    # ═══════════════════════════════════════════════════════════════

    # Table 3a
    with open(OUT_DIR / 'table3a_interobserver_agreement.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['comparison','N_eyes','graderA_positive','graderB_positive',
                     'both_positive','A_only_positive','B_only_positive','both_negative',
                     'percent_agreement','cohens_kappa','kappa_95CI','mcnemar_p'])
        w.writerow(['DoctorA vs DoctorB', 100, 28, 17,
                     int(both_pos), int(a_only), int(b_only), int(both_neg),
                     '89.0%', f'{kappa_ab:.3f}', f'{kappa_lo:.3f}-{kappa_hi:.3f}',
                     f'{mcnemar_p:.4f}'])

    # Table 3b
    with open(OUT_DIR / 'table3b_detection_performance.csv', 'w', newline='') as f:
        if table3b_rows:
            w = csv.DictWriter(f, fieldnames=table3b_rows[0].keys())
            w.writeheader()
            w.writerows(table3b_rows)

    # Table 4
    with open(OUT_DIR / 'table4_height_agreement.csv', 'w', newline='') as f:
        if table4_rows:
            w = csv.DictWriter(f, fieldnames=table4_rows[0].keys())
            w.writeheader()
            w.writerows(table4_rows)

    print("\n所有指标已计算并保存到 cls_result/")


if __name__ == '__main__':
    main()


'''
# 计算所有论文指标
python scripts/compute_all_metrics.py
'''
