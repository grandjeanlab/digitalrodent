#This script converts single-subject NIfTI files into a standard BIDS-compliant structure, using a TSV file that lists the participant IDs.

import os
import re
import shutil
import pandas as pd

# ---- init variables ----
source_folder = '/project/4180000.73/MRI_scan_Sex_Diff'   #folder with nifti + tsv 
analysis_folder = '/project/4180000.73/MRI_scan_Sex_Diff_bid' # location bids folder + results
bids_folder = os.path.join(analysis_folder, 'bids')
metadata_path = os.path.join(source_folder, 'participants.tsv')   
     
# ---- load metadata ----
df = pd.read_csv(metadata_path, sep='\t', dtype={'subject_id': str, 'session': str})

pattern = re.compile(r'(sub-\w+)_ses-(\d+)_task-rest_acq-EPI_bold\.nii\.gz')

n_ok = 0
n_skip = 0

for fname in os.listdir(source_folder):
    if not fname.endswith('.nii.gz'):
        continue

    match = pattern.match(fname)
    if not match:
        print(f'skip (no match): {fname}')
        n_skip += 1
        continue

    subject_ID, session_num = match.groups()
    session_ID = f"ses-{session_num}"

    new_name = f"{subject_ID}_{session_ID}_task-rest_run-1_bold.nii.gz"

    dest_dir = os.path.join(bids_folder, subject_ID, session_ID, 'func')
    os.makedirs(dest_dir, exist_ok=True)

    shutil.copy2(
        os.path.join(source_folder, fname),
        os.path.join(dest_dir, new_name)
    )
    print(f'{fname} -> {new_name}')
    n_ok += 1

print(f'\ndone. {n_ok} ok, {n_skip} skip.')
