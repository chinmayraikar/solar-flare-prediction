import numpy as np
from astropy.time import Time

ROOT = r'C:\isro_hackathon\may1-jun25_helios'
SOLEXS_ROOT = r'C:\isro_hackathon\may1-jun25_solex'

# Load HEL1OS
helios_ctr  = np.load(ROOT + r'\helios_ctr.npy')
helios_isot = np.load(ROOT + r'\helios_isot.npy')

peak_idx = np.argmax(helios_ctr)
print(f"HEL1OS peak: CTR={helios_ctr[peak_idx]:.0f} at {helios_isot[peak_idx]}")

# Load SoLEXS (still in MET seconds)
solexs_time   = np.load(SOLEXS_ROOT + r'\combined_time.npy')
solexs_counts = np.load(SOLEXS_ROOT + r'\combined_counts.npy')

# Convert SoLEXS time to ISOT using our verified function
MJDREFI = 40587
def solexs_met_to_isot(met_seconds):
    mjd = MJDREFI + np.asarray(met_seconds) / 86400.0
    return Time(mjd, format='mjd', scale='utc').isot

# Find SoLEXS data within +/- 10 minutes of the HEL1OS peak time
peak_time = Time(helios_isot[peak_idx], format='isot', scale='utc')
window_start = (peak_time - 600/86400).mjd  # 10 min before, in MJD
window_end   = (peak_time + 600/86400).mjd  # 10 min after, in MJD

solexs_mjd = MJDREFI + solexs_time / 86400.0
mask = (solexs_mjd >= window_start) & (solexs_mjd <= window_end)

print(f"\nSoLEXS counts in +/-10min window around HEL1OS peak:")
print(f"  Number of bins: {np.sum(mask)}")
if np.sum(mask) > 0:
    print(f"  Min: {solexs_counts[mask].min():.1f}")
    print(f"  Max: {solexs_counts[mask].max():.1f}")
    print(f"  Mean: {solexs_counts[mask].mean():.1f}")
    
    local_peak_idx = np.argmax(solexs_counts[mask])
    matched_times = solexs_mjd[mask]
    matched_counts = solexs_counts[mask]
    peak_solexs_isot = Time(matched_times[local_peak_idx], format='mjd', scale='utc').isot
    print(f"  SoLEXS peak in window: {matched_counts[local_peak_idx]:.1f} at {peak_solexs_isot}")
else:
    print("  No SoLEXS data found in this window (might be a GTI gap)")