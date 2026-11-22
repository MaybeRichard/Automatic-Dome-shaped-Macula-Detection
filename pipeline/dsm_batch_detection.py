# Batch DSM detection using the deterministic geometric pipeline.

import csv
import argparse
from pathlib import Path
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dsm_detection import analyze_patient


def main():
    parser = argparse.ArgumentParser(description='Batch DSM detection for extracted eye directories')
    parser.add_argument('--input', '-i', required=True,
                        help='Directory containing one subdirectory per eye')
    parser.add_argument('--output', '-o', default='dsm_detection_results.csv',
                        help='Output CSV path')
    parser.add_argument('--seg-subdir', default='segmentation_unet',
                        help='Subdirectory containing scan_*_contours.json files')
    parser.add_argument('--threshold', type=float, default=50.0,
                        help='Eye-level height threshold in micrometers')
    args = parser.parse_args()

    data_dir = Path(args.input).expanduser().resolve()
    out_csv = Path(args.output).expanduser().resolve()
    if not data_dir.is_dir():
        parser.error(f'Input directory does not exist: {data_dir}')

    patients = sorted([d for d in data_dir.iterdir()
                       if d.is_dir() and (d / args.seg_subdir).exists()])
    print(f"共 {len(patients)} 例待检测")

    rows = []
    for pdir in tqdm(patients, desc="V6 Detection"):
        name = pdir.name
        # 解析patient_id和eye
        parts = name.split('_')
        patient_id = parts[0]
        eye = 'OD' if '_OD_' in name else ('OS' if '_OS_' in name else 'unknown')

        try:
            results = analyze_patient(str(pdir), args.seg_subdir, args.threshold)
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
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    n_pos = sum(1 for r in rows if r['is_dsm'])
    print(f"\n完成: {len(rows)} 眼, {n_pos} DSM阳性 ({n_pos/len(rows)*100:.1f}%)")
    print(f"保存: {out_csv}")


if __name__ == '__main__':
    main()


'''
# Batch detection
python pipeline/dsm_batch_detection.py --input /path/to/extracted_eyes \
    --output dsm_detection_results.csv
'''
