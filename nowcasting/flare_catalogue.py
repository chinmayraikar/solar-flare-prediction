import numpy as np
import pandas as pd
from astropy.time import Time

ROOT = r'C:\isro_hackathon'
SOLEXS_ROOT = r'C:\isro_hackathon\may1-jun25_solex'

# ──────────────────────────────────────────────────────────────────
# STEP 0: Load data
# ──────────────────────────────────────────────────────────────────
print("Loading data...")

solexs_time_raw = np.load(SOLEXS_ROOT + r'\combined_time.npy')   # MET seconds
solexs_counts   = np.load(SOLEXS_ROOT + r'\combined_counts.npy')

helios_mjd  = np.load(ROOT + r'\helios_mjd_full.npy')
helios_ctr  = np.load(ROOT + r'\helios_ctr_full.npy')
helios_isot = np.load(ROOT + r'\helios_isot_full.npy')

# Convert SoLEXS MET -> MJD (verified MJDREFI=40587 from header check)
MJDREFI = 40587
solexs_mjd = MJDREFI + solexs_time_raw / 86400.0

print(f"SoLEXS: {len(solexs_mjd):,} bins")
print(f"HEL1OS: {len(helios_mjd):,} bins")

# ──────────────────────────────────────────────────────────────────
# DIAGNOSTICS — run once to sanity check both instruments
# ──────────────────────────────────────────────────────────────────
def diagnose(mjd, flux, name):
    dt_sec = np.diff(mjd) * 86400.0
    print(f"\n[{name}] diagnostics")
    print(f"  n = {len(mjd)}, time range = {mjd.min():.3f} - {mjd.max():.3f} MJD")
    print(f"  cadence (sec): median={np.median(dt_sec):.3f}  min={dt_sec.min():.3f}  max={dt_sec.max():.3f}")
    print(f"  flux: min={np.nanmin(flux):.3f}  max={np.nanmax(flux):.3f}  "
          f"mean={np.nanmean(flux):.3f}  std={np.nanstd(flux):.3f}")
    print(f"  NaNs in flux: {np.isnan(flux).sum()}")
    print(f"  sorted (monotonic increasing)? {np.all(dt_sec >= 0)}")

diagnose(solexs_mjd, solexs_counts, "SoLEXS")
diagnose(helios_mjd, helios_ctr, "HEL1OS")

# ──────────────────────────────────────────────────────────────────
# STEP 1: Generic flare-extraction function (time-based rolling window)
# ──────────────────────────────────────────────────────────────────
def extract_flares(mjd, flux, rolling_window_sec=900, threshold_sigma=5.0,
                    min_duration_sec=60, merge_gap_sec=120, instrument_name="?",
                    noise_model="gaussian"):
    """
    Scans a light curve and extracts discrete flare events.

    mjd, flux          : arrays, same length, time-sorted
    rolling_window_sec  : window size IN SECONDS (time-based, not sample-count)
                           for the rolling background estimate. This matters a lot
                           for irregularly-sampled / event-mode data like HEL1OS,
                           where a fixed sample-count window can span wildly
                           different real time intervals depending on local data
                           density.
    threshold_sigma     : how many std-devs (or Poisson-sigma) above background
                           counts as 'elevated'
    min_duration_sec    : discard candidate events shorter than this
    merge_gap_sec        : merge two candidate events if gap between them is smaller than this
    noise_model          : "gaussian" (rolling std) or "poisson" (sqrt(background)).
                           Use "poisson" for low-count-rate data (typical of
                           HEL1OS hard X-ray counts), since a Gaussian std-based
                           threshold underperforms when counts are low and the
                           noise is intrinsically Poisson-distributed.
    """
    n = len(flux)

    # Ensure sorted by time (defensive — should already be sorted)
    order = np.argsort(mjd)
    mjd = np.asarray(mjd)[order]
    flux = np.asarray(flux)[order]

    # --- Time-based rolling background (median) and noise ---
    # Convert MJD -> pandas datetime so we can use a real time-based rolling window
    times = pd.to_datetime(mjd, unit='D', origin='1858-11-17')  # MJD epoch
    s = pd.Series(flux, index=times)

    window_str = f"{rolling_window_sec}s"
    background = s.rolling(window=window_str, center=True, min_periods=5).median()
    rolling_std = s.rolling(window=window_str, center=True, min_periods=5).std()

    background = background.fillna(np.nanmedian(flux)).to_numpy()
    rolling_std = rolling_std.fillna(np.nanstd(flux)).to_numpy()
    rolling_std = np.where(rolling_std <= 0, 1.0, rolling_std)

    if noise_model == "poisson":
        # Poisson noise: sigma ~ sqrt(counts). Guard against zero/negative background.
        poisson_noise = np.sqrt(np.clip(background, a_min=1.0, a_max=None))
        # Use the larger of the Poisson estimate and a small floor based on rolling
        # std, in case the rolling std picks up structure the Poisson model misses
        # (e.g. instrumental noise).
        noise = np.maximum(poisson_noise, 0.5 * rolling_std)
    else:
        noise = rolling_std

    threshold = background + threshold_sigma * noise

    above = flux > threshold

    print(f"  [{instrument_name}] threshold range: {np.nanmin(threshold):.2f} - {np.nanmax(threshold):.2f}")
    print(f"  [{instrument_name}] flux range: {np.nanmin(flux):.2f} - {np.nanmax(flux):.2f}")
    print(f"  [{instrument_name}] points above threshold: {above.sum()} / {n}")

    # --- Group consecutive 'above threshold' points into candidate events ---
    events = []
    in_event = False
    event_start_idx = None

    for i in range(n):
        if above[i] and not in_event:
            in_event = True
            event_start_idx = i
        elif not above[i] and in_event:
            in_event = False
            events.append((event_start_idx, i - 1))
    if in_event:
        events.append((event_start_idx, n - 1))

    print(f"  [{instrument_name}] Raw candidate events (pre-merge): {len(events)}")

    # --- Merge events that are close together (gap < merge_gap_sec) ---
    merged_events = []
    for ev in events:
        if merged_events:
            prev_start, prev_end = merged_events[-1]
            gap_days = mjd[ev[0]] - mjd[prev_end]
            gap_sec = gap_days * 86400
            if gap_sec <= merge_gap_sec:
                merged_events[-1] = (prev_start, ev[1])  # extend previous event
                continue
        merged_events.append(ev)

    print(f"  [{instrument_name}] After merging close events: {len(merged_events)}")

    # --- Build flare records: start, peak, end, peak value ---
    flares = []
    for start_idx, end_idx in merged_events:
        duration_sec = (mjd[end_idx] - mjd[start_idx]) * 86400
        if duration_sec < min_duration_sec:
            continue  # discard too-short blips

        segment = flux[start_idx:end_idx + 1]
        peak_offset = np.argmax(segment)
        peak_idx = start_idx + peak_offset

        flares.append({
            'start_mjd': mjd[start_idx],
            'peak_mjd':  mjd[peak_idx],
            'end_mjd':   mjd[end_idx],
            'peak_value': flux[peak_idx],
            'duration_sec': duration_sec,
            'background_at_peak': background[peak_idx],
        })

    print(f"  [{instrument_name}] Final flares (after min-duration filter): {len(flares)}")
    return flares


# ──────────────────────────────────────────────────────────────────
# STEP 2: Run extraction independently on each instrument
# ──────────────────────────────────────────────────────────────────
print("\n--- Extracting SoLEXS flares ---")
solexs_flares = extract_flares(
    solexs_mjd, solexs_counts,
    rolling_window_sec=900,     # 15-min time-based window
    threshold_sigma=5.0,
    min_duration_sec=60,
    merge_gap_sec=120,
    instrument_name="SoLEXS",
    noise_model="gaussian",     # soft X-ray counts are high-rate enough for Gaussian stats
)

print("\n--- Extracting HEL1OS flares ---")
helios_flares = extract_flares(
    helios_mjd, helios_ctr,
    rolling_window_sec=300,     # shorter window: hard X-ray bursts tend to be sharper/shorter
    threshold_sigma=4.0,
    min_duration_sec=30,
    merge_gap_sec=120,
    instrument_name="HEL1OS",
    noise_model="poisson",      # low-count-rate hard X-ray data: Poisson noise model
)

# If HEL1OS still detects ~0 flares after this fix, it's a strong signal the
# underlying assumption (genuine flare signal exists above background in this
# energy/count range) needs revisiting -- e.g. try threshold_sigma=3.0, or
# check whether helios_ctr needs a units/background-subtraction correction
# before this stage.

# ──────────────────────────────────────────────────────────────────
# STEP 3: Merge into master catalogue via time-coincidence
# ──────────────────────────────────────────────────────────────────
print("\n--- Merging into master catalogue ---")

COINCIDENCE_WINDOW_SEC = 300  # 5 minutes

master_catalogue = []
helios_matched = [False] * len(helios_flares)

for sf in solexs_flares:
    match = None
    for j, hf in enumerate(helios_flares):
        if helios_matched[j]:
            continue
        gap_sec = abs(sf['peak_mjd'] - hf['peak_mjd']) * 86400
        if gap_sec <= COINCIDENCE_WINDOW_SEC:
            match = (j, hf)
            break

    if match:
        j, hf = match
        helios_matched[j] = True
        # Signed lead time: positive means HEL1OS (hard X-ray) peaked BEFORE
        # SoLEXS (soft X-ray) -- this is the expected impulsive-vs-gradual phase
        # ordering (Neupert effect) and is exactly the precursor signal the
        # forecasting model will want to learn from.
        lead_time_sec = (sf['peak_mjd'] - hf['peak_mjd']) * 86400
        master_catalogue.append({
            'solexs_start': sf['start_mjd'],
            'solexs_peak':  sf['peak_mjd'],
            'solexs_end':   sf['end_mjd'],
            'solexs_peak_value': sf['peak_value'],
            'helios_start': hf['start_mjd'],
            'helios_peak': hf['peak_mjd'],
            'helios_end': hf['end_mjd'],
            'helios_peak_value': hf['peak_value'],
            'lead_time_sec': lead_time_sec,
            'detected_in': 'Both',
        })
    else:
        master_catalogue.append({
            'solexs_start': sf['start_mjd'],
            'solexs_peak':  sf['peak_mjd'],
            'solexs_end':   sf['end_mjd'],
            'solexs_peak_value': sf['peak_value'],
            'helios_start': None,
            'helios_peak': None,
            'helios_end': None,
            'helios_peak_value': None,
            'lead_time_sec': None,
            'detected_in': 'SoLEXS only',
        })

# Add HEL1OS-only flares (not matched to any SoLEXS event)
for j, hf in enumerate(helios_flares):
    if not helios_matched[j]:
        master_catalogue.append({
            'solexs_start': None,
            'solexs_peak':  None,
            'solexs_end':   None,
            'solexs_peak_value': None,
            'helios_start': hf['start_mjd'],
            'helios_peak': hf['peak_mjd'],
            'helios_end': hf['end_mjd'],
            'helios_peak_value': hf['peak_value'],
            'lead_time_sec': None,
            'detected_in': 'HEL1OS only',
        })

# Sort master catalogue by whichever peak time is available
def sort_key(entry):
    return entry['solexs_peak'] if entry['solexs_peak'] is not None else entry['helios_peak']

master_catalogue.sort(key=sort_key)

# ──────────────────────────────────────────────────────────────────
# STEP 4: Print and save results
# ──────────────────────────────────────────────────────────────────
print(f"\n{'='*70}")
print(f"MASTER CATALOGUE: {len(master_catalogue)} total flare events")
print(f"{'='*70}")

both_count = sum(1 for e in master_catalogue if e['detected_in'] == 'Both')
solexs_only = sum(1 for e in master_catalogue if e['detected_in'] == 'SoLEXS only')
helios_only = sum(1 for e in master_catalogue if e['detected_in'] == 'HEL1OS only')

print(f"Detected in BOTH instruments : {both_count}")
print(f"SoLEXS only                  : {solexs_only}")
print(f"HEL1OS only                  : {helios_only}")

print(f"\n{'Peak Time (UTC)':<26}{'SoLEXS pk':<12}{'HEL1OS pk':<12}{'Lead(s)':<10}{'Detected in':<15}")
print("-" * 75)
for e in master_catalogue:
    peak_mjd = e['solexs_peak'] if e['solexs_peak'] is not None else e['helios_peak']
    peak_isot = Time(peak_mjd, format='mjd', scale='utc').isot
    sv = f"{e['solexs_peak_value']:.0f}" if e['solexs_peak_value'] is not None else "-"
    hv = f"{e['helios_peak_value']:.0f}" if e['helios_peak_value'] is not None else "-"
    lt = f"{e['lead_time_sec']:.0f}" if e['lead_time_sec'] is not None else "-"
    print(f"{peak_isot:<26}{sv:<12}{hv:<12}{lt:<10}{e['detected_in']:<15}")

# Save to CSV
import csv
csv_path = ROOT + r'\master_flare_catalogue.csv'
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['peak_time_utc',
                      'solexs_start_utc', 'solexs_peak_utc', 'solexs_end_utc', 'solexs_peak_value',
                      'helios_start_utc', 'helios_peak_utc', 'helios_end_utc', 'helios_peak_value',
                      'lead_time_sec', 'detected_in'])
    for e in master_catalogue:
        peak_mjd = e['solexs_peak'] if e['solexs_peak'] is not None else e['helios_peak']
        peak_isot = Time(peak_mjd, format='mjd', scale='utc').isot
        s_start = Time(e['solexs_start'], format='mjd', scale='utc').isot if e['solexs_start'] else ''
        s_peak  = Time(e['solexs_peak'], format='mjd', scale='utc').isot if e['solexs_peak'] else ''
        s_end   = Time(e['solexs_end'], format='mjd', scale='utc').isot if e['solexs_end'] else ''
        h_start = Time(e['helios_start'], format='mjd', scale='utc').isot if e['helios_start'] else ''
        h_peak  = Time(e['helios_peak'], format='mjd', scale='utc').isot if e['helios_peak'] else ''
        h_end   = Time(e['helios_end'], format='mjd', scale='utc').isot if e['helios_end'] else ''
        writer.writerow([peak_isot,
                          s_start, s_peak, s_end, e['solexs_peak_value'],
                          h_start, h_peak, h_end, e['helios_peak_value'],
                          e['lead_time_sec'], e['detected_in']])

print(f"\n✓ Saved master catalogue to {csv_path}")