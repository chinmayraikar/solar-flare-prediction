from astropy.io import fits
import numpy as np
import glob
import os

# Pull from BOTH HEL1OS folders
ROOTS = [
    r'C:\isro_hackathon\may1-jun13_helios',
    r'C:\isro_hackathon\jun14-jun25_helios',
]
lc_files = []
for root in ROOTS:
    lc_files += glob.glob(os.path.join(root, '**', 'lightcurve_czt1.fits'), recursive=True)
lc_files = sorted(lc_files)

print(f"Found {len(lc_files)} HEL1OS CZT1 lightcurve files total\n")

all_isot = []
all_ctr  = []
all_mjd  = []

for lc_path in lc_files:
    try:
        with fits.open(lc_path) as hdul:
            data = hdul[5].data   # broadband 18-160 keV
            mjd  = data['MJD']
            isot = data['ISOT']
            ctr  = data['CTR']
        
        all_mjd.append(mjd)
        all_isot.append(isot)
        all_ctr.append(ctr)
        
        day_label = os.path.basename(os.path.dirname(os.path.dirname(lc_path)))
        print(f"✓ {day_label}: {len(mjd)} bins, "
              f"nonzero={np.sum(ctr>0)} ({np.sum(ctr>0)/len(ctr)*100:.1f}%), "
              f"max CTR={ctr.max():.0f}")
    except Exception as e:
        print(f"✗ Error on {lc_path}: {e}")

# ── Combine, dedupe overlaps, sort ──────────────────────────────
mjd_combined  = np.concatenate(all_mjd)
isot_combined = np.concatenate(all_isot)
ctr_combined  = np.concatenate(all_ctr)

sort_idx = np.argsort(mjd_combined)
mjd_combined  = mjd_combined[sort_idx]
isot_combined = isot_combined[sort_idx]
ctr_combined  = ctr_combined[sort_idx]

# Remove exact duplicate timestamps (in case of any overlapping files)
_, unique_idx = np.unique(mjd_combined, return_index=True)
mjd_combined  = mjd_combined[unique_idx]
isot_combined = isot_combined[unique_idx]
ctr_combined  = ctr_combined[unique_idx]

print(f"\n{'='*50}")
print(f"FULL COMBINED HEL1OS SUMMARY")
print(f"{'='*50}")
print(f"Total files processed : {len(lc_files)}")
print(f"Total time bins        : {len(mjd_combined):,}")
print(f"Time span              : {mjd_combined[-1] - mjd_combined[0]:.1f} days")
print(f"Date range             : {isot_combined[0]} to {isot_combined[-1]}")
print(f"CTR range               : {ctr_combined.min():.0f} to {ctr_combined.max():.0f}")

# ── Save to a shared, top-level location ────────────────────────
OUT = r'C:\isro_hackathon'
np.save(os.path.join(OUT, 'helios_mjd_full.npy'), mjd_combined)
np.save(os.path.join(OUT, 'helios_isot_full.npy'), isot_combined)
np.save(os.path.join(OUT, 'helios_ctr_full.npy'), ctr_combined)

print(f"\n✓ Saved combined HEL1OS arrays to {OUT}")