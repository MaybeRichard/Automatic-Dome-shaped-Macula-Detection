# V5批量DSM检测：对全量患者目录运行dsm_detection_v5并汇总结果到CSV
# 输出：data/results/dsm_detection_v5_all.csv

import csv
import os
import sys
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'scripts'))
from dsm_detection_v5 import analyze_patient

DATA_DIR = Path(PROJECT_ROOT) / 'data' / 'extracted' / 'matched_file_new'
OUT_CSV = Path(PROJECT_ROOT) / 'data' / 'results' / 'dsm_detection_v5_all.csv'


def main():
    patients = sorted([d for d in DATA_DIR.iterdir()
                       if d.is_dir() and (d / 'segmentation_unet').exists()])
    print(f"共 {len(patients)} 例待检测")

    rows = []
    for pdir in tqdm(patients, desc="V5 Detection"):
        name = pdir.name
        # 解析patient_id和eye
        parts = name.split('_')
        patient_id = parts[0]
        eye = 'OD' if '_OD_' in name else ('OS' if '_OS_' in name else 'unknown')

        try:
            results = analyze_patient(str(pdir), 'segmentation_unet', 50.0)
            eye_r = results['eye_level']

            # 从max_height对应的scan取截面积
            max_cs_area = 0
            if eye_r['max_scan_idx'] is not None:
                for sr in results['scan_results']:
                    if sr['scan_idx'] == eye_r['max_scan_idx']:
                        max_cs_area = sr.get('cross_section_area_um2', 0)
                        break

            rows.append({
                'patient_id': patient_id,
                'eye': eye,
                'folder': name,
                'max_height_um': round(eye_r['max_height_um'], 1),
                'is_dsm': int(eye_r['is_dsm']),
                'n_positive': eye_r['n_positive'],
                'n_gradable': eye_r['n_gradable'],
                'max_scan_idx': eye_r['max_scan_idx'],
                'max_base_width_um': round(eye_r.get('max_base_width_um', 0), 1),
                'dsm_orientation': eye_r.get('dsm_orientation', 'none'),
                'steepness_index': round(eye_r.get('steepness_index', 0), 4),
                'footprint_area_um2': round(eye_r.get('footprint_area_um2', 0), 0),
                'max_cross_section_area_um2': round(max_cs_area, 0),
            })
        except Exception as e:
            rows.append({
                'patient_id': patient_id, 'eye': eye, 'folder': name,
                'max_height_um': 0, 'is_dsm': 0, 'n_positive': 0,
                'n_gradable': 0, 'max_scan_idx': None,
                'max_base_width_um': 0, 'dsm_orientation': 'none',
                'steepness_index': 0, 'footprint_area_um2': 0,
                'max_cross_section_area_um2': 0,
            })

    FIELDS = ['patient_id', 'eye', 'folder', 'max_height_um', 'is_dsm',
              'n_positive', 'n_gradable', 'max_scan_idx',
              'max_base_width_um', 'dsm_orientation', 'steepness_index',
              'footprint_area_um2', 'max_cross_section_area_um2']
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    n_pos = sum(1 for r in rows if r['is_dsm'])
    print(f"\n完成: {len(rows)} 眼, {n_pos} DSM阳性 ({n_pos/len(rows)*100:.1f}%)")
    print(f"保存: {OUT_CSV}")


if __name__ == '__main__':
    main()


'''
# V5全量检测
python scripts/dsm_batch_detection_v5.py
'''
