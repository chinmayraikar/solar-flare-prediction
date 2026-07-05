import numpy as np
from astropy.time import Time

ROOT = r'C:\isro_hackathon'
SOLEXS_ROOT = r'C:\isro_hackathon\may1-jun25_solex'

helios_ctr  = np.load(ROOT + r'\helios_ctr_full.npy')
helios_isot = np.load(ROOT + r'\helios_isot_full.npy')
helios_mjd  = np.load(ROOT + r'\helios_mjd_full.npy')

peak_idx = np.argmax(helios_ctr)
print(f"HEL1OS peak: CTR={helios_ctr[peak_idx]:.0f} at {helios_isot[peak_idx]}")

solexs_time   = np.load(SOLEXS_ROOT + r'\combined_time.npy')
solexs_counts = np.load(SOLEXS_ROOT + r'\combined_counts.npy')

MJDREFI = 40587
solexs_mjd = MJDREFI + solexs_time / 86400.0

peak_mjd = helios_mjd[peak_idx]
window = 600 / 86400.0  # 10 min in days

mask = (solexs_mjd >= peak_mjd - window) & (solexs_mjd <= peak_mjd + window)

print(f"\nSoLEXS counts in +/-10min window around HEL1OS peak:")
print(f"  Number of bins: {np.sum(mask)}")
if np.sum(mask) > 0:
    matched_counts = solexs_counts[mask]
    matched_mjd    = solexs_mjd[mask]
    
    local_peak_idx = np.argmax(matched_counts)
    peak_solexs_isot = Time(matched_mjd[local_peak_idx], format='mjd', scale='utc').isot
    
    print(f"  Min: {matched_counts.min():.1f}")
    print(f"  Max: {matched_counts.max():.1f}")
    print(f"  Mean: {matched_counts.mean():.1f}")
    print(f"  SoLEXS peak in window: {matched_counts[local_peak_idx]:.1f} at {peak_solexs_isot}")
else:
    print("  No SoLEXS data found in this window (might be a GTI gap)")