import pandas as pd
import glob
import os
from parsing import extract_and_clean_dump

# ──────────────────────────────────────────────────────────────────
# STEP 1: Find all dump folders across both date ranges
# ──────────────────────────────────────────────────────────────────
ROOTS = [
    r'C:\isro_hackathon\may1-jun13_helios',
    r'C:\isro_hackathon\jun14-jun25_helios',
]

# Each dump folder contains 'aux', 'cdte', 'czt' subfolders
# We identify them by looking for folders that contain a 'czt' subfolder
dump_folders = []
for root in ROOTS:
    for dirpath, dirnames, filenames in os.walk(root):
        if 'czt' in dirnames and 'cdte' in dirnames:
            dump_folders.append(dirpath)

dump_folders = sorted(dump_folders)
print(f"Found {len(dump_folders)} dump folders total\n")

# ──────────────────────────────────────────────────────────────────
# STEP 2: Loop over every dump folder and extract + clean
# ──────────────────────────────────────────────────────────────────
all_frames = []
failed = []

for i, folder in enumerate(dump_folders):
    label = os.path.basename(folder)
    print(f"[{i+1}/{len(dump_folders)}] Processing: {label}")
    try:
        cleaned = extract_and_clean_dump(folder)
        if cleaned is not None and len(cleaned) > 0:
            all_frames.append(cleaned)
            print(f"  ✓ {len(cleaned)} seconds of clean data")
        else:
            print(f"  ⚠ No usable data returned — skipping")
            failed.append(folder)
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        failed.append(folder)

print(f"\n{'='*60}")
print(f"Processed: {len(all_frames)} folders OK, {len(failed)} failed")

if not all_frames:
    print("No data loaded at all — check your folder structure and parsing.py")
    exit()

# ──────────────────────────────────────────────────────────────────
# STEP 3: Combine all days into one DataFrame
# ──────────────────────────────────────────────────────────────────
print("\nCombining all days...")
combined = pd.concat(all_frames, ignore_index=True)

# Sort by time and drop duplicates (in case of overlapping dumps)
combined = combined.sort_values('ISOT').drop_duplicates(subset='ISOT').reset_index(drop=True)

print(f"Total combined rows : {len(combined):,}")
print(f"Date range          : {combined['ISOT'].iloc[0]} → {combined['ISOT'].iloc[-1]}")

# ──────────────────────────────────────────────────────────────────
# STEP 4: Weighted HXR flux (same as your original script)
# ──────────────────────────────────────────────────────────────────
print("\nComputing weighted HXR flux...")

w_cdte = 1.0
w_czt  = 0.5 / 32.0

combined['total_hxr_flux'] = (
    w_cdte * (combined['ctr_cdte1'] + combined['ctr_cdte2']) +
    w_czt  * (combined['ctr_czt1']  + combined['ctr_czt2'])
)

# Basic sanity check
print(f"HXR flux range: {combined['total_hxr_flux'].min():.2f} — {combined['total_hxr_flux'].max():.2f}")
print(f"NaNs in HXR flux: {combined['total_hxr_flux'].isna().sum()}")

# ──────────────────────────────────────────────────────────────────
# STEP 5: Preview and save
# ──────────────────────────────────────────────────────────────────
print("\n--- Pipeline Output Preview ---")
print(combined[['ISOT', 'ctr_cdte1', 'ctr_czt1', 'total_hxr_flux']].head(10))

OUT_CSV = r'C:\isro_hackathon\cleaned_helios_full.csv'
OUT_NPY = r'C:\isro_hackathon'

combined.to_csv(OUT_CSV, index=False)
print(f"\n✓ Saved full CSV to {OUT_CSV}")

# Also save as .npy for fast loading in the catalogue/LSTM scripts
import numpy as np
np.save(os.path.join(OUT_NPY, 'helios_mjd_full.npy'),  combined['MJD'].to_numpy())
np.save(os.path.join(OUT_NPY, 'helios_isot_full.npy'), combined['ISOT'].to_numpy())
np.save(os.path.join(OUT_NPY, 'helios_ctr_full.npy'),  combined['total_hxr_flux'].to_numpy())

print(f"✓ Saved updated .npy arrays to {OUT_NPY}")

if failed:
    print(f"\n⚠ These folders failed and were skipped:")
    for f in failed:
        print(f"  {f}")