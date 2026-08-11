# Solar Power Plant Analysis: Data Cleaning, EDA, Anomaly Detection & Forecasting

**Plant:** PS_002 — 1.0 MW (AC) fixed-structure bifacial solar plant, Rio de Janeiro, Brazil
**Data period:** March 26, 2024 – June 9, 2025 (~15 months, 15-minute resolution)
**Stack:** Python, pandas, numpy, matplotlib, seaborn, scikit-learn

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Data Overview](#2-data-overview)
3. [Data Cleaning](#3-data-cleaning)
4. [Exploratory Data Analysis](#4-exploratory-data-analysis)
5. [Feature Engineering: Deriving a True Performance Ratio](#5-feature-engineering-deriving-a-true-performance-ratio)
6. [Preventive Analysis: Anomaly Detection](#6-preventive-analysis-anomaly-detection)
7. [Predictive Analysis: Power Forecasting](#7-predictive-analysis-power-forecasting)
8. [Limitations & Future Work](#8-limitations--future-work)
9. [Key Takeaways](#9-key-takeaways)

---

## 1. Project Overview

This project takes raw 15-minute inverter and weather sensor data from a real solar plant and builds a complete analysis pipeline: cleaning the data honestly (rather than papering over gaps), exploring it to understand normal plant behavior, engineering a physically correct performance metric, and using that foundation to build both a **preventive maintenance tool** (anomaly detection) and a **predictive tool** (power output forecasting).

A theme worth calling out up front: several "obvious" first-pass calculations turned out to be wrong in ways that weren't apparent until we cross-checked them against physics and the plant's own metadata. Those corrections are documented here rather than hidden, because they materially changed the results and are the kind of thing that quietly breaks real-world analyses if left unchecked.

---

## 2. Data Overview

Three source files, all specific to plant `PS_002`:

| File | Rows | Columns | Grain |
|---|---|---|---|
| `PSI_002.csv` (inverter data) | 169,344 | 15 | 15-min, per inverter (4 inverters: 41–44) |
| `PSS_002.csv` (sensor/weather data) | 42,336 | 28 | 15-min, per plant |
| `power_station_metadata.csv` | 51 | 10 | static, per plant (only PS_002 used here) |

Key metadata for PS_002: `nominal_power_mw = 1.0`, `is_panel_bifacial = True`, `number_of_panels = 2560`, `panel_area_mm2 = 6688.93184` (later found to be mislabeled — see Section 5), `panel_bifaciality_coefficient = 0.7`, `panel_efficiency_percentage = 20.7`, `structure_type = FIXED`.

---

## 3. Data Cleaning

### 3.1 Missing value investigation

Rather than blanket-filling missing values, we first characterized *why* they were missing.

```python
print((psi.isna().mean() * 100).round(2))
print((pss.isna().mean() * 100).round(2))
```

**Findings:**
- `interpolated_keys_*` columns: 99.94–99.99% empty across both files — dead columns, dropped.
- PSS columns `battery_voltage`, `precipitation_accumulated_mm`, `tracker_albedo_index`, `wind_direction_degrees`: **100% empty** — this plant's sensor suite simply doesn't report these — dropped.
- Real, fixable gaps: PSI power/temperature columns ~2.57% missing; PSS weather columns ~1.95% missing.

### 3.2 Characterizing the real gaps before fixing them

We cross-checked missing power readings against `document_count_total_active_power_w` and found **100% of missing rows had `document_count = 0`** — confirming these were true data-collection gaps (inverter sent nothing), not corrupted readings.

We then measured gap *lengths* per inverter using a change-point/group technique:

```python
psi_sorted['is_missing'] = psi_sorted['total_active_power_w'].isna()
psi_sorted['gap_group'] = (psi_sorted['is_missing'] != psi_sorted['is_missing'].shift()).cumsum()
gap_lengths = psi_sorted[psi_sorted['is_missing']].groupby(['inverter_id', 'gap_group']).size()
```

**Findings:** median gap = 6 steps (1.5 hrs), 75th percentile = 24 steps (6 hrs), max = 118 steps (~29.5 hrs). Critically, the longest gaps occurred **simultaneously across all four inverters**, indicating whole-plant outages (grid/comms failure) rather than single-inverter faults.

### 3.3 Cleaning strategy: interpolate short gaps, flag long ones

```python
psi_sorted[power_cols] = (
    psi_sorted.groupby('inverter_id')[power_cols]
    .transform(lambda s: s.interpolate(method='time', limit=8, limit_direction='both'))
)
psi_sorted['plant_offline'] = psi_sorted['total_active_power_w'].isna()
```

Gaps ≤ 2 hours (`limit=8` steps) were interpolated (time-aware, per-inverter). Gaps longer than that were **left as missing and explicitly flagged** (`plant_offline`) rather than guessed at — of the original 4,349 missing rows, 1,926 were safely recovered and 2,423 were honestly flagged as real outages. The same approach was applied to the weather data (`sensor_offline` flag).

### 3.4 Fixing physically impossible values

Negative irradiance readings (`ghi_irradiance_wm2`, `poa_irradiance_wm2`, and — caught in a later pass — `gri_irradiance_wm2`) were confirmed to be night-time sensor noise (concentrated at hours 0–8 and 20–23) and clipped to zero:

```python
merged['ghi_irradiance_wm2'] = merged['ghi_irradiance_wm2'].clip(lower=0)
merged['poa_irradiance_wm2'] = merged['poa_irradiance_wm2'].clip(lower=0)
merged['gri_irradiance_wm2'] = merged['gri_irradiance_wm2'].clip(lower=0)  # caught in a later pass, see Section 5
```

Negative `total_reactive_power_var` values (57,291 of them) were **left untouched** — reactive power is directional (inductive/capacitive), so negatives are physically valid, not an error.

### 3.5 Merge

PSI + PSS + metadata were merged on `datetime` + `ps_id` (left join, keeping PSI's full 169,344 rows) then joined to plant metadata on `ps_id`/`id`. Result: a clean, deduplication-checked (`0` duplicate inverter+timestamp rows) table of **169,344 rows × 24 columns**, saved as `PS_002_cleaned.csv`.

---

## 4. Exploratory Data Analysis

**Overall output:** Total plant power tracked the plant's rated capacity closely (~1.0 × 10⁶ W peaks), with a clear repeating daily cycle and occasional deep dips.

**Daily peak power (plant-level, corrected):** An early version of this analysis mistakenly took the max of `total_active_power_w` *before* summing across the four inverters, producing peaks of ~250 kW instead of the true plant total (~1 MW). Corrected by summing across inverters first, then taking the daily max — a good example of a silent granularity bug that would have distorted everything downstream if not caught visually.

**Power vs. irradiance:** A scatter of `total_active_power_w` against `poa_irradiance_wm2` showed a strong, near-linear relationship up to ~700–800 W/m², then a hard ceiling around 250 kW/inverter (1 MW plant total) — the inverter's AC rating. Points falling well below the main trend at high irradiance were flagged as anomaly candidates.

**Early performance-ratio proxy (power ÷ irradiance):** Before deriving a true PR (Section 5), a simplified proxy (`power / irradiance`) was used to sanity-check the data. Filtering to irradiance > 200 W/m² (avoiding unstable near-zero-denominator readings), 1,402 clearly low-performance readings were found, split almost evenly across all four inverters (339–358 each) and scattered across many different dates — a strong signal that most underperformance events are **weather-driven, not equipment-specific**.

**Inverter comparison:** Box plots of performance ratio by inverter showed nearly identical medians and spread across all four units — no single inverter is a chronic underperformer.

**Seasonal trend:** Monthly average performance ratio stayed within a narrow band (270–310, on the early proxy scale) across all 15 months — no detectable degradation trend over this window (expected, given typical panel degradation of ~0.5%/year is not yet visible at 15 months).

**Temperature effect:** Performance ratio declined predictably as panel temperature rose (from ~400 at 15–20°C down to ~220–250 at 60–65°C on the proxy scale) — consistent with the plant's stated `panel_temperature_coefficient = 0.34`. This confirmed temperature-driven output loss is *normal* behavior that any anomaly detector must account for, not flag as a fault.

---

## 5. Feature Engineering: Deriving a True Performance Ratio

This section documents a series of corrections that took the metric from a rough proxy to an industry-standard, physically defensible Performance Ratio (PR) — including two real mistakes that were caught and fixed along the way.

### 5.1 The standard PR formula (IEC 61724)

```
Pnorm = Pnominal × (G_poa / G_stc)      # G_stc = 1000 W/m²
PR = Pactual / Pnorm
```

### 5.2 First attempt — and why it wasn't real PR

Our EDA metric (`power / irradiance`) was not capacity-normalized and produced values in the 250–400 range with no interpretable ceiling — a rough proxy, not true PR.

### 5.3 Adding bifacial gain

The plant's panels are bifacial (`is_panel_bifacial = True`, `panel_bifaciality_coefficient = 0.7`). Naive PR (using front-side POA irradiance only as the basis for `Pnorm`) systematically *underestimates* expected power for a bifacial system, since it ignores the rear-side gain from ground-reflected light. Fixed by using the plant's `gri_irradiance_wm2` (ground-reflected irradiance) sensor reading:

```python
plant_ts['effective_irradiance_wm2'] = (
    plant_ts['poa_irradiance_wm2'] + plant_ts['panel_bifaciality_coefficient'] * plant_ts['gri_irradiance_wm2']
)
```

**Bug caught here:** `gri_irradiance_wm2` had not been included in the Section 3.4 clipping pass. Its negative values (min −43.56) were propagating into `effective_irradiance_wm2` and occasionally driving it slightly negative or near-zero — causing extreme, unstable PR values (max ~1,580, some large negative values). Fixed retroactively by clipping this column too.

### 5.4 A mistaken "loss derate" — caught and reverted

With bifacial gain correctly added, median PR still sat around 1.10 (i.e. seemingly >100% of theoretical maximum). An attempt was made to fix this by applying an assumed 10% system-loss derate — but the derate was mistakenly applied to the **expected power (denominator)** rather than being understood as already implicit in actual output, which mathematically *increased* PR further (1.10 → 1.22) instead of decreasing it. This was recognized as backwards, both computationally and conceptually — real-world system losses already show up in `total_active_power_w` (the numerator), and artificially shrinking the denominator on top of that isn't "modeling losses," it's an arbitrary rescale. The derate was reverted.

### 5.5 The real cause: nominal_power_mw is an AC rating, not DC nameplate capacity

Investigating further, `panel_area_mm2` was checked for a units error:

```python
area_per_panel_m2 = ps002_meta['panel_area_mm2'] / ps002_meta['number_of_panels']
# = 2.6129 -> a physically realistic panel size in m², despite the column being labeled "mm2"
```

This confirmed the column is **mislabeled** — the values are already in m², not mm². Using the corrected units, the plant's true DC nameplate capacity was derived from first principles:

```python
power_per_panel_w = area_per_panel_m2 * (panel_efficiency_percentage / 100) * 1000  # STC formula
total_dc_capacity_mw = (power_per_panel_w * number_of_panels) / 1_000_000
# = 1.385 MW, vs. metadata nominal_power_mw = 1.0 MW
# Implied DC:AC ratio (ILR) = 1.38 — a normal, deliberate oversizing ratio for utility-scale plants
```

This confirmed `nominal_power_mw` (1.0 MW) is the plant's **AC/inverter capacity** (matching the ~1 MW output ceiling seen in EDA), not the DC panel nameplate capacity the PR formula requires as `Pnominal`. Recomputing PR using the correct 1.385 MW DC capacity:

```python
plant_ts['expected_power_w'] = (plant_ts['effective_irradiance_wm2'] / 1000) * (1.385 * 1_000_000)
plant_ts['pr'] = plant_ts['total_active_power_w'] / plant_ts['expected_power_w']
```

**Result:** median PR = **0.793**, IQR = **0.70–0.90** — squarely in the textbook-normal 0.75–0.85 range for a real-world plant. This became the metric used for all downstream anomaly detection.

---

## 6. Preventive Analysis: Anomaly Detection

### 6.1 Rolling, time-aware baseline features

Because the working dataset (`pr_valid`, filtered to irradiance > 200 W/m² to avoid unstable low-light ratios) has unevenly spaced rows, a **time-based** rolling window (not a row-count window) was used so "4 hours" always means 4 real hours:

```python
pr_valid_indexed = pr_valid.set_index('datetime')
pr_valid['pr_rolling_mean_4h'] = pr_valid_indexed['pr'].rolling('4h', min_periods=4).mean().values
pr_valid['pr_rolling_std_4h']  = pr_valid_indexed['pr'].rolling('4h', min_periods=4).std().values
pr_valid['pr_deviation'] = pr_valid['pr'] - pr_valid['pr_rolling_mean_4h']
pr_valid['z_score'] = pr_valid['pr_deviation'] / pr_valid['pr_rolling_std_4h']
```

### 6.2 Statistical rule — first pass, then hardened

An initial rule (`z_score < -2 AND pr < 0.4`) flagged 195 anomalies. Comparing it against an Isolation Forest model (Section 6.3) revealed two blind spots:

1. **Gradual decline into failure**: when PR had already been trending down for hours before hitting zero, the *local* rolling baseline was also low, so a reading of exactly 0 didn't register as statistically extreme relative to its own (already-bad) recent average — even though it was clearly bad in absolute terms.
2. **Zero-variance windows**: sustained multi-hour outages produced a rolling standard deviation of 0 (every value in the window identical), making `z_score` undefined (NaN) — these rows were silently excluded by the original rule.

**Final hybrid rule:**

```python
severe_absolute   = pr_valid['pr'] < 0.2
relative_anomaly  = (pr_valid['z_score'] < -2) & (pr_valid['pr'] < 0.4)
sustained_outage  = pr_valid['z_score'].isna() & (pr_valid['pr_rolling_mean_4h'] < 0.1) & (pr_valid['pr'] < 0.1)
pr_valid['is_anomaly_statistical'] = severe_absolute | relative_anomaly | sustained_outage

pr_valid['is_sensor_spike'] = pr_valid['pr'] > 1.3   # separate category: implausible PR, likely sensor drift
```

**Result:** 357 underperformance anomalies (1.41% → up from the original rule's 195 after fixing the blind spots) plus 113 sensor-spike events, tracked as a **separate** category since they likely need a different maintenance response (recalibrate a sensor vs. inspect an inverter).

### 6.3 Machine learning layer: Isolation Forest

```python
feature_cols = ['pr', 'pr_deviation', 'panel_temperature_celsius',
                 'ambient_temperature_celsius', 'wind_speed_ms', 'poa_irradiance_wm2']
iso_forest = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
model_data['is_anomaly_ml'] = iso_forest.fit_predict(model_data[feature_cols]) == -1
```

This catches multi-variable patterns a single-metric rule can't (e.g. unusual temperature/wind/PR combinations). 251 anomalies flagged (2.0%, matching the configured contamination rate).

### 6.4 Validation

After hardening the statistical rule, agreement between the two methods improved substantially — from 94/251 (37%) to **154/251 (61%)** overlap. The remaining 97 ML-only flags represent genuinely subtle multivariate patterns worth manual review in a production deployment, rather than being forced into an explicit rule.

**Findings:** low-performance events are spread evenly across all four inverters and across the full date range — consistent with predominantly weather/grid-driven causes rather than a single failing component, though the underperformance and sensor-spike anomaly logs remain available for ongoing per-event review.

---

## 7. Predictive Analysis: Power Forecasting

### 7.1 Setup

Target: `total_active_power_w`. Rows flagged `plant_offline` or `sensor_offline` during cleaning were excluded (41,611 rows retained) so the model isn't trained on known-bad data.

**Cyclical time encoding:** raw `hour` (0–23) and `day_of_year` (1–365) treat adjacent time points (e.g. 23:00 and 00:00) as numerically far apart. Fixed with sine/cosine encoding, which maps each cycle onto a circle:

```python
forecast_data['hour_sin'] = np.sin(2 * np.pi * forecast_data['hour'] / 24)
forecast_data['hour_cos'] = np.cos(2 * np.pi * forecast_data['hour'] / 24)
forecast_data['day_sin']  = np.sin(2 * np.pi * forecast_data['day_of_year'] / 365)
forecast_data['day_cos']  = np.cos(2 * np.pi * forecast_data['day_of_year'] / 365)
```

**Chronological (not random) train/test split** — essential for time series, to avoid leaking future information into training:

```python
split_point = int(len(forecast_data) * 0.8)
train, test = forecast_data.iloc[:split_point], forecast_data.iloc[split_point:]
# Train: 2024-03-26 to 2025-03-15 (~12 months, one full seasonal cycle)
# Test:  2025-03-15 to 2025-06-09 (~3 months, genuinely unseen)
```

### 7.2 Model

```python
rf_model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)
```

Features: `poa_irradiance_wm2`, `ghi_irradiance_wm2`, `gri_irradiance_wm2`, `ambient_temperature_celsius`, `panel_temperature_celsius`, `wind_speed_ms`, `hour_sin/cos`, `day_sin/cos`. (Deliberately excludes DC power/reactive power — those wouldn't be available ahead of time in a real forecasting scenario.)

### 7.3 Results

| Metric | Value |
|---|---|
| MAE | 30,850 W |
| R² | 0.9104 |
| MAE as % of DC nameplate capacity (1.385 MW) | 2.23% |

For context, commercial solar forecasting services commonly report 5–10% MAE — this result is competitive, though it benefits from having access to co-located, same-timestamp weather sensor readings (a more favorable setup than a pure day-ahead weather-forecast-based system).

**Feature importance:** `poa_irradiance_wm2` alone accounts for 96.1% of model importance — the forecast is, practically speaking, a (nonlinear) function of irradiance. This means real-world forecast quality will depend heavily on the quality of the *irradiance forecast* fed into the model.

**Error analysis:** Raw MAE appeared to rise with irradiance, but this was mostly a scale artifact (bigger readings, bigger absolute errors). Switching to percentage error revealed a more specific and informative pattern — a U-shape, worst in the 750–983 W/m² band (44.4% mean error) and much better elsewhere (12–24%). This band is the transition zone just below the inverter's clipping ceiling (~1 MW), where some readings are still rising and others have already hit the cap — inherently the hardest, most nonlinear region of the power curve to predict from 15-minute-resolution irradiance.

---

## 8. Limitations & Future Work

- **Single plant, single year of full data:** degradation trends and rare failure modes need multi-year, multi-plant data to detect reliably.
- **PR still carries approximation:** the 0.7 bifaciality coefficient is a generic industry figure, not empirically calibrated to this specific plant; a single-point GRI sensor may not represent the whole array's rear-side gain; system losses (inverter efficiency, wiring, soiling) are not modeled explicitly, only implicitly reflected in actual output.
- **Forecast model needs an irradiance forecast to be useful ahead of time** — as built, it uses same-timestamp weather readings, not a true day-ahead forecast pipeline.
- **97 ML-only anomaly flags remain unexplained** by either rule — a candidate list for manual engineering review, or for a future iteration of the hybrid rule.
- **Sensor-spike events appeared to increase in frequency/magnitude through 2025** in initial visual inspection — flagged but not yet formally investigated; a natural next step (possible irradiance sensor calibration drift).
- **Next steps:** validate against a second plant to test generalizability; add a proper loss-adjusted PR for reporting purposes; build a lightweight day-ahead forecast pipeline using external weather-forecast APIs instead of ground-truth sensor data.

---

## 9. Key Takeaways

1. Rigorous, honest data cleaning (flagging what we can't safely fix, rather than silently imputing) laid the foundation for everything after it.
2. A metric is only as trustworthy as the assumptions behind it — three separate corrections (bifacial gain, a reverted derate mistake, and AC-vs-DC capacity) were needed before PR was physically defensible.
3. A simple statistical rule and a machine learning model caught different failure patterns — combining and validating them against each other produced a stronger, more complete detector than either alone.
4. A forecasting model with strong aggregate accuracy (R² = 0.91) can still have a specific, well-defined weak spot (the pre-clipping transition zone) — aggregate metrics alone can hide where a model actually struggles.
