import numpy as np
import pandas as pd
from astropy.time import Time

# ==========================================
# PATHS — update these if your files are elsewhere
# ==========================================
SOLEXS_TIME_PATH   = r'C:\isro_hackathon\may1-jun25_solex\combined_time.npy'
SOLEXS_COUNTS_PATH = r'C:\isro_hackathon\may1-jun25_solex\combined_counts.npy'
HELIOS_MJD_PATH    = r'C:\isro_hackathon\helios_mjd_full.npy'
HELIOS_CTR_PATH    = r'C:\isro_hackathon\helios_ctr_full.npy'

MJDREFI = 40587  # Aditya-L1 MET epoch (verified from SoLEXS FITS headers)

# ==========================================
# 1. LOAD DATA FROM YOUR EXISTING .NPY FILES
# ==========================================
print("Loading data...")

solexs_time_raw = np.load(SOLEXS_TIME_PATH)   # MET seconds
solexs_counts   = np.load(SOLEXS_COUNTS_PATH)
helios_mjd_raw  = np.load(HELIOS_MJD_PATH)
helios_ctr      = np.load(HELIOS_CTR_PATH)

# Convert SoLEXS MET seconds → MJD
solexs_mjd = MJDREFI + solexs_time_raw / 86400.0

# Convert MJD → pandas DatetimeIndex (UTC) for both instruments
# MJD epoch: 1858-11-17
solexs_times = pd.to_datetime(solexs_mjd,    unit='D', origin='1858-11-17', utc=True)
helios_times = pd.to_datetime(helios_mjd_raw, unit='D', origin='1858-11-17', utc=True)

# Build DataFrames
solexs_df = pd.DataFrame({'sxr_flux': solexs_counts}, index=solexs_times)
helios_df = pd.DataFrame({'total_hxr_flux': helios_ctr},  index=helios_times)

# Remove duplicate timestamps and sort
solexs_df = solexs_df[~solexs_df.index.duplicated(keep='first')].sort_index()
helios_df = helios_df[~helios_df.index.duplicated(keep='first')].sort_index()

# Resample both to a common 10-second grid so they can be merged
solexs_df = solexs_df.resample('10s').mean().ffill()
helios_df = helios_df.resample('10s').mean().ffill()

print(f"SoLEXS: {len(solexs_df):,} bins | {solexs_df.index[0]} → {solexs_df.index[-1]}")
print(f"HEL1OS: {len(helios_df):,} bins | {helios_df.index[0]} → {helios_df.index[-1]}")

# ==========================================
# 2. MERGE INTO MASTER TIMELINE
# ==========================================
print("\nMerging timelines...")

master_df = pd.merge(
    solexs_df, helios_df,
    left_index=True, right_index=True,
    how='outer'
)

# Forward-fill then zero-fill any remaining gaps
master_df['sxr_flux']       = master_df['sxr_flux'].ffill().fillna(0)
master_df['total_hxr_flux'] = master_df['total_hxr_flux'].ffill().fillna(0)

print(f"Master timeline: {len(master_df):,} bins | "
      f"{master_df.index[0]} → {master_df.index[-1]}")

# ==========================================
# 3. ADAPTIVE-GAIN VELOCITY SNR DETECTOR
# ==========================================
print("\nRunning flare detection...")

BG_WINDOW = "30min"

# ── SoLEXS (soft X-ray) detection ────────────────────────────────

# Rolling background using MAD (Median Absolute Deviation) — more robust
# than std for data with occasional large spikes (i.e. the flares themselves)
master_df['sxr_bg_median'] = (
    master_df['sxr_flux']
    .rolling(window=BG_WINDOW, closed='left', min_periods=5)
    .median()
    .fillna(master_df['sxr_flux'].mean())
)

rolling_abs_dev = (master_df['sxr_flux'] - master_df['sxr_bg_median']).abs()
master_df['sxr_mad'] = (
    rolling_abs_dev
    .rolling(window=BG_WINDOW, closed='left', min_periods=5)
    .median()
    .fillna(rolling_abs_dev.median())
)

# 1.4826 * MAD ≈ std for Gaussian noise; clip to a minimum floor proportional
# to background so quiet periods don't trigger on tiny absolute fluctuations
min_flux_floor = master_df['sxr_bg_median'] * 0.02
master_df['sxr_robust_std'] = (1.4826 * master_df['sxr_mad']).clip(lower=min_flux_floor)

# Absolute flux breach: current flux > background + 4σ
master_df['sxr_breached'] = master_df['sxr_flux'] > (
    master_df['sxr_bg_median'] + 4.0 * master_df['sxr_robust_std']
)

# Velocity (rate of rise): difference over 2 minutes (12 bins at 10s cadence)
master_df['sxr_vel_2min'] = master_df['sxr_flux'].diff(periods=12)

vel_bg_med = (
    master_df['sxr_vel_2min']
    .rolling(window=BG_WINDOW, closed='left', min_periods=5)
    .median()
    .fillna(0)
)
vel_bg_mad = (
    (master_df['sxr_vel_2min'] - vel_bg_med).abs()
    .rolling(window=BG_WINDOW, closed='left', min_periods=5)
    .median()
    .fillna(0.1)
)

# Adaptive noise floor: scales with background so high-activity days don't
# generate excessive false alarms from inflated baseline noise
adaptive_vel_floor = master_df['sxr_bg_median'] * 0.015
master_df['vel_robust_std'] = (1.4826 * vel_bg_mad).clip(lower=adaptive_vel_floor)

# Velocity Z-score: how unusual is the current rate of rise?
master_df['vel_zscore'] = (
    (master_df['sxr_vel_2min'] - vel_bg_med) / master_df['vel_robust_std']
)

# Impulsive onset: velocity Z-score exceeds 4.5σ (raised to suppress thermal drifts)
master_df['impulsive_onset'] = master_df['vel_zscore'] > 4.5
master_df['sxr_active'] = master_df['sxr_breached'] | master_df['impulsive_onset']

# Require 3 consecutive active bins (30 seconds) to confirm a real onset
sxr_alert = (
    (master_df['sxr_active'].rolling(window=3).sum() == 3) &
    (master_df['sxr_active'].rolling(window=3).sum().shift(1) < 3)
)

# ── HEL1OS (hard X-ray) detection ────────────────────────────────
# Shorter 15-min background window: hard X-ray bursts are impulsive and short
# (often peak before soft X-ray — the Neupert effect)
master_df['hxr_bg_median'] = (
    master_df['total_hxr_flux']
    .rolling(window="15min", closed='left', min_periods=5)
    .median()
    .fillna(master_df['total_hxr_flux'].median())
)

rolling_hxr_dev = (master_df['total_hxr_flux'] - master_df['hxr_bg_median']).abs()
master_df['hxr_robust_std'] = (
    (1.4826 * rolling_hxr_dev
     .rolling(window="15min", closed='left', min_periods=5)
     .median())
    .fillna(0.5)
    .clip(lower=0.1)
)

master_df['hxr_active_raw'] = master_df['total_hxr_flux'] > (
    master_df['hxr_bg_median'] + 3.5 * master_df['hxr_robust_std']
)

master_df['hxr_vel_2min'] = master_df['total_hxr_flux'].diff(periods=12)
hxr_vel_med = (
    master_df['hxr_vel_2min']
    .rolling(window="15min", closed='left', min_periods=5)
    .median()
    .fillna(0)
)
hxr_vel_mad = (
    (master_df['hxr_vel_2min'] - hxr_vel_med).abs()
    .rolling(window="15min", closed='left', min_periods=5)
    .median()
    .fillna(0.1)
)
master_df['hxr_vel_breached_raw'] = master_df['hxr_vel_2min'] > (
    hxr_vel_med + 3.5 * 1.4826 * hxr_vel_mad
)

master_df['hxr_combined_active'] = (
    master_df['hxr_active_raw'] | master_df['hxr_vel_breached_raw']
)

# ==========================================
# 4. EVENT ISOLATION ENGINE
# ==========================================
print("Isolating events...")

final_events  = []
is_locked_out = False
alert_trigger_time = None

for current_time in master_df.index:
    current_flux   = master_df.loc[current_time, 'sxr_flux']
    current_zscore = master_df.loc[current_time, 'vel_zscore']

    # ── Lockout logic: prevent duplicate triggers for the same flare ──
    if is_locked_out:
        minutes_elapsed = (current_time - alert_trigger_time).total_seconds() / 60.0

        lookback_start = max(
            current_time - pd.Timedelta(minutes=3),
            master_df.index[0]
        )

        # Reset lockout when rate-of-rise has fully decayed back to zero or negative
        is_velocity_spent = (
            master_df.loc[lookback_start:current_time, 'sxr_vel_2min'] <= 0.0
        ).all()

        # Safety valve: re-arm early if an extreme stacked event is incoming
        if current_zscore > 5.0 and minutes_elapsed >= 4.0:
            is_locked_out = False
        elif minutes_elapsed >= 5.0 and is_velocity_spent:
            is_locked_out = False
            alert_trigger_time = None
        else:
            continue

    if not sxr_alert.loc[current_time]:
        continue

    # ── Validate kinematic trajectory (must continue accelerating) ────
    lookahead_end = min(
        current_time + pd.Timedelta(minutes=5),
        master_df.index[-1]
    )

    peak_onward_zscore = master_df.loc[current_time:lookahead_end, 'vel_zscore'].max()
    future_flux        = master_df.loc[current_time:lookahead_end, 'sxr_flux']
    flux_growth_ratio  = (future_flux.max() - current_flux) / (current_flux + 1e-5)

    # Discard noise ripples that don't sustain
    if peak_onward_zscore < 4.5 and flux_growth_ratio < 0.12:
        continue

    # ── HEL1OS fusion: check for coincident hard X-ray activity ──────
    # Look 1 min before and 6 min after — asymmetric because hard X-ray
    # (HEL1OS) often peaks BEFORE soft X-ray (Neupert effect), so the
    # hard X-ray signal may already be present before the SoLEXS trigger
    window_start = max(current_time - pd.Timedelta(minutes=1), master_df.index[0])
    window_end   = min(current_time + pd.Timedelta(minutes=6), master_df.index[-1])

    hxr_window    = master_df.loc[window_start:window_end, 'hxr_combined_active']
    hxr_confirmed = hxr_window.sum() >= 3  # at least 30 seconds of HXR activity

    if hxr_confirmed:
        classification = "HIGH-CONFIDENCE ERUPTIVE FLARE (BOTH INSTRUMENTS)"
        # Compute HEL1OS lead time relative to SoLEXS trigger
        hxr_active_times = hxr_window[hxr_window].index
        if len(hxr_active_times) > 0:
            first_hxr = hxr_active_times[0]
            lead_time_sec = (current_time - first_hxr).total_seconds()
        else:
            lead_time_sec = 0.0
    else:
        classification = "THERMAL-DOMINANT MICRO-FLARE (SoLEXS only)"
        lead_time_sec  = None

    final_events.append({
        'time':          current_time,
        'type':          classification,
        'sxr_flux':      current_flux,
        'hxr_flux':      master_df.loc[current_time, 'total_hxr_flux'],
        'vel_zscore':    current_zscore,
        'lead_time_sec': lead_time_sec,
    })

    is_locked_out      = True
    alert_trigger_time = current_time

# ==========================================
# 5. REPORT
# ==========================================
both_count  = sum(1 for e in final_events if 'BOTH' in e['type'])
solexs_only = sum(1 for e in final_events if 'SoLEXS only' in e['type'])

print(f"\n{'='*70}")
print(f"DETECTION REPORT")
print(f"Analysis window : {master_df.index.min().strftime('%Y-%m-%d')} → "
      f"{master_df.index.max().strftime('%Y-%m-%d')}")
print(f"Total events    : {len(final_events)}")
print(f"  Both instruments (high confidence) : {both_count}")
print(f"  SoLEXS only (micro-flare)          : {solexs_only}")
print(f"{'='*70}\n")

for event in final_events:
    lt = f"{event['lead_time_sec']:.0f}s HXR lead" if event['lead_time_sec'] is not None else "no HXR lead"
    print(f"[{event['time'].strftime('%Y-%m-%d %H:%M:%S')}] {event['type']}")
    print(f"  SoLEXS flux : {event['sxr_flux']:.1f}  |  HEL1OS flux : {event['hxr_flux']:.1f}  |  "
          f"Vel Z-score : {event['vel_zscore']:.2f}  |  {lt}")
    print("-" * 70)

# ==========================================
# 6. SAVE TO CSV
# ==========================================
if final_events:
    out_df = pd.DataFrame(final_events)
    out_path = r'C:\isro_hackathon\detected_flares.csv'
    out_df.to_csv(out_path, index=False)
    print(f"\n✓ Saved {len(final_events)} events to {out_path}")
else:
    print("\nNo events detected. Try lowering threshold_sigma or checking data quality.")
    print("Diagnostic — master_df flux ranges:")
    print(f"  SoLEXS sxr_flux      : {master_df['sxr_flux'].min():.1f} – {master_df['sxr_flux'].max():.1f}")
    print(f"  HEL1OS total_hxr_flux: {master_df['total_hxr_flux'].min():.1f} – {master_df['total_hxr_flux'].max():.1f}")
    print(f"  SoLEXS vel_zscore max: {master_df['vel_zscore'].max():.2f}")
    print(f"  sxr_alert triggers   : {sxr_alert.sum()}")