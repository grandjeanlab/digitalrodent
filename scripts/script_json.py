#create json file for each subject

import json
import os

# --- CONFIGURATION ---
MASTER_JSON_FILE = 'task-rest_acq-geEPI_bold.json' 

def create_clean_bids_json():
    # Check if the master file exists
    if not os.path.exists(MASTER_JSON_FILE):
        print(f"Error: Master file '{MASTER_JSON_FILE}' is missing in the current directory!")
        return

    with open(MASTER_JSON_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Walk through all directories
    for root, dirs, files in os.walk('.'):
        # Enter only directories that end with 'func'
        if root.endswith('func'):
            for file in files:
                # Look for NIfTI files
                if file.endswith('.nii.gz'):
                    # Create the corresponding JSON filename
                    json_name = file.replace('.nii.gz', '.json')
                    json_path = os.path.join(root, json_name)
                    
                    # Save the JSON
                    with open(json_path, 'w', encoding='utf-8') as f:
                        json.dump(data, f, indent=4)
                    
                    print(f"Done: {json_path}")

if __name__ == "__main__":
    create_clean_bids_json()