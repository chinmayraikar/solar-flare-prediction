from astropy.io import fits
import numpy as np
import glob
import os
import re

# ── Root folder containing all extracted day-folders ───────────────
ROOT = r'C:\isro_hackathon\may1-jun25_solex'

# ── Step 1: Find every .lc.gz file, anywhere in the nested folders ─
lc_files = glob.glob(os.path.join(ROOT, '**', '*_SDD2_L1.lc.gz'), recursive=True)
lc_files = sorted(lc_files)

print(f"Found {len(lc_files)} light curve files\n")

all_time   = []
all_counts = []
day_summary = []

for lc_path in lc_files:
    # Matching GTI file lives in the same folder
    gti_path = lc_path.replace('.lc.gz', '.gti.gz')
    
    if not os.path.exists(gti_path):
        print(f"⚠ Skipping {os.path.basename(lc_path)} — no matching GTI file found")
        continue
    
    # Extract date from filename for logging (e.g. 20260501)
    match = re.search(r'(\d{8})', os.path.basename(lc_path))
    date_str = match.group(1) if match else "unknown"
    
    try:
        with fits.open(lc_path) as hdul:
            time   = hdul[1].data['TIME']
            counts = hdul[1].data['COUNTS']
        
        with fits.open(gti_path) as hdul:
            gti_starts = hdul[1].data['START']
            gti_stops  = hdul[1].data['STOP']
        
        # GTI filter
        mask = np.zeros(len(time), dtype=bool)
        for s, e in zip(gti_starts, gti_stops):
            mask |= (time >= s) & (time <= e)
        
        # Also drop NaNs
        valid = mask & ~np.isnan(counts)
        
        time_clean   = time[valid]
        counts_clean = counts[valid]
        
        all_time.append(time_clean)
        all_counts.append(counts_clean)
        
        day_summary.append((date_str, len(time), len(time_clean)))
        print(f"✓ {date_str}: {len(time)} total bins → {len(time_clean)} clean bins "
              f"({len(time_clean)/len(time)*100:.1f}% kept)")
        
    except Exception as e:
        print(f"✗ Error processing {os.path.basename(lc_path)}: {e}")

# ── Step 2: Combine everything ──────────────────────────────────────
if len(all_time) == 0:
    print("\n No valid data found — check your folder path!")
else:
    time_combined   = np.concatenate(all_time)
    counts_combined = np.concatenate(all_counts)
    
    # Sort by time just in case days weren't in order
    sort_idx = np.argsort(time_combined)
    time_combined   = time_combined[sort_idx]
    counts_combined = counts_combined[sort_idx]
    
    print(f"\n{'='*50}")
    print(f"COMBINED DATASET SUMMARY")
    print(f"{'='*50}")
    print(f"Total days processed   : {len(day_summary)}")
    print(f"Total clean time bins  : {len(time_combined):,}")
    print(f"Time span              : {(time_combined[-1]-time_combined[0])/86400:.1f} days")
    print(f"Count range            : {counts_combined.min():.1f} to {counts_combined.max():.1f}")
    print(f"Mean background        : {np.median(counts_combined):.1f} counts/s")
    
    # ── Step 3: Save combined arrays ────────────────────────────────
    out_time   = os.path.join(ROOT, 'combined_time.npy')
    out_counts = os.path.join(ROOT, 'combined_counts.npy')
    
    np.save(out_time, time_combined)
    np.save(out_counts, counts_combined)
    
    print(f"\n✓ Saved: {out_time}")
    print(f"✓ Saved: {out_counts}")
    print(f"\nThese .npy files are now your full combined, GTI-filtered dataset.")
    print(f"Load them anytime with: np.load('combined_time.npy')")