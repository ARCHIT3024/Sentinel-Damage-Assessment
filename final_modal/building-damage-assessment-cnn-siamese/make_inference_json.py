import json
import os
from glob import glob

XBD_ROOT = 'E:/Data Science Project/final_modal/xBD/'

with open('constants/splits/all_disaster_splits.json') as f:
    original = json.load(f)

new_split = {}
skipped = 0
kept = 0

for disaster, splits in original.items():
    all_paths = splits.get('train', []) + splits.get('val', []) + splits.get('test', [])
    train_only_paths = [p for p in all_paths if 'raw/train' in p or 'raw\\train' in p]

    valid_paths = []
    for p in train_only_paths:
        # Build the mask path the same way make_smaller_tiles.py does
        mask_path = os.path.join(XBD_ROOT, p.replace('labels', 'targets_border2'))
        mask_file = glob(mask_path + '_pre_disaster_b2.*')
        if mask_file:
            valid_paths.append(p)
            kept += 1
        else:
            skipped += 1

    if valid_paths:
        new_split[disaster] = {'train': [], 'val': [], 'test': valid_paths}
        print(f"{disaster}: {len(valid_paths)} valid paths")

with open('constants/splits/train_only_splits.json', 'w') as f:
    json.dump(new_split, f, indent=4)

print(f"\nKept: {kept} | Skipped (no mask): {skipped}")
print("Done!")