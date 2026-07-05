import numpy as np

ROOT = r'C:\isro_hackathon'

helios_mjd = np.load(ROOT + r'\helios_mjd_full.npy')
helios_ctr = np.load(ROOT + r'\helios_ctr_full.npy')

BIN_SIZE_SEC = 30  # rebin to 30-second windows, summing counts

# Convert MJD to seconds-from-start for binning math
t_sec = (helios_mjd - helios_mjd[0]) * 86400
bin_idx = (t_sec // BIN_SIZE_SEC).astype(int)

n_bins = bin_idx.max() + 1
rebinned_ctr = np.zeros(n_bins)
rebinned_mjd = np.zeros(n_bins)
counts_per_bin = np.zeros(n_bins)

np.add.at(rebinned_ctr, bin_idx, helios_ctr)
np.add.at(counts_per_bin, bin_idx, 1)

# bin "time" = the mean MJD of points landing in that bin
sum_mjd = np.zeros(n_bins)
np.add.at(sum_mjd, bin_idx, helios_mjd)
valid = counts_per_bin > 0
rebinned_mjd[valid] = sum_mjd[valid] / counts_per_bin[valid]

# Keep only bins that actually had data
rebinned_mjd = rebinned_mjd[valid]
rebinned_ctr = rebinned_ctr[valid]

print(f"Original HEL1OS bins: {len(helios_ctr):,}")
print(f"Rebinned to {BIN_SIZE_SEC}s: {len(rebinned_ctr):,} bins")
print(f"New median: {np.median(rebinned_ctr):.1f}")
print(f"New std: {np.std(rebinned_ctr):.1f}")
print(f"New max: {rebinned_ctr.max():.0f}")

np.save(ROOT + r'\helios_mjd_30s.npy', rebinned_mjd)
np.save(ROOT + r'\helios_ctr_30s.npy', rebinned_ctr)
print("\nSaved rebinned HEL1OS arrays.")