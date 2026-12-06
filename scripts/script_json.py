"""
Create a BIDS JSON sidecar for each functional NIfTI file,
copying the content of the top-level master JSON.
"""

import json
import os

# --- CONFIGURATION ---
MASTER_JSON_FILE = 'task-rest_acq-geEPI_bold.json'
SKIP_DIRS = {'derivatives', 'sourcedata', 'code', '.git'}
OVERWRITE = False


def create_bids_sidecars(bids_root='.'):
    master_path = os.path.join(bids_root, MASTER_JSON_FILE)
    if not os.path.exists(master_path):
        print(f"Error: master file '{master_path}' not found.")
        return

    with open(master_path, 'r', encoding='utf-8') as fin:
        sidecar = json.load(fin)

    for root, dirs, files in os.walk(bids_root):
        # Don't descend into non-raw folders
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]

        if os.path.basename(root) != 'func':
            continue

        for fname in files:
            if fname.endswith('.nii.gz'):
                json_name = fname[:-len('.nii.gz')] + '.json'
            elif fname.endswith('.nii'):
                json_name = fname[:-len('.nii')] + '.json'
            else:
                continue

            json_path = os.path.join(root, json_name)
            if os.path.exists(json_path) and not OVERWRITE:
                print(f"Skipped (exists): {json_path}")
                continue

            with open(json_path, 'w', encoding='utf-8') as fout:
                json.dump(sidecar, fout, indent=4)
            print(f"Done: {json_path}")


if __name__ == '__main__':
    create_bids_sidecars()
