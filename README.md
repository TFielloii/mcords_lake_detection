# MCoRDS Antarctic Subglacial Lake Detection

Preprocessing pipeline for detecting subglacial Antarctic lakes from MCoRDS (Multi-Channel Coherent Radar Depth Sounder) L1B radar echogram data, developed as part of research at Embry-Riddle Aeronautical University under Dr. Prashant Shekhar.

---

## Background

Subglacial lakes are bodies of liquid water trapped beneath Antarctic ice sheets. Detecting them is important for understanding ice sheet dynamics, basal melt rates, and subglacial hydrology. This project uses airborne radar data collected by NASA's Operation IceBridge to identify lake signatures in radar echograms.

MCoRDS records radar returns through the ice column. A subglacial lake produces a distinctive signal:
- **Anomalously bright reflection** — water reflects radar ~10–20 dB stronger than rock or ice
- **Flat bedrock trace** — the ice–water interface is hydraulically level, unlike rough bedrock
- **Specular return** — a smooth water surface creates a mirror-like, coherent reflection

---

## Pipeline Overview

```
1. Discover MCoRDS dataset files (.nc and .csv)
2. Load and clean the Antarctic lake inventory
3. Load L1B flight telemetry and label lake-overlapping segments
4. Extract amplitude echogram for a target flight frame
5. Detect bedrock peaks via scipy.signal.find_peaks
6. Fit ALPS (Adaptive Lasso P-spline) regression over detected peaks
7. Detect lake candidates using derivative flatness + amplitude anomaly
8. Detect lake boundaries using a 1D Sobel along the bedrock horizon
9. Visualize results
```

---

## Lake Detection Methods

### ALPS Spline Regression (step 6)
The bedrock depth profile is noisy — not every trace has a cleanly detectable peak. An **Adaptive Lasso P-spline** (from Shekhar et al.) is fit over the detected peaks to produce:
- A smooth continuous estimate of bedrock depth along the flight path
- A first derivative indicating how steeply the bedrock slopes
- 95% confidence intervals on both the fit and the derivative

### Derivative Flatness + Amplitude Anomaly (step 7)
A region is flagged as a lake candidate if it simultaneously satisfies three conditions:
1. **Flat bedrock** — the spline's first derivative is below a threshold (near-zero slope)
2. **Confident fit** — the derivative confidence interval is narrow (low uncertainty)
3. **Bright reflection** — the bedrock amplitude is anomalously high relative to a rolling baseline along the flight

Short isolated runs are discarded as noise; only sustained regions are retained.

### 1D Sobel Edge Detection (step 8)
The bedrock amplitude is extracted as a 1D profile along the flight path, and `numpy.gradient` (equivalent to a 1D Sobel filter) is applied. Subglacial lakes cause an abrupt jump in brightness at entry and exit — these appear as large-magnitude gradient values and are flagged as lake boundaries.

Combining both methods: agreement between a gradient edge and a candidate region is a strong indicator of a real lake boundary.

---

## Repository Contents

| File | Description |
|---|---|
| `mcords_lake_detection.py` | Main preprocessing pipeline |
| `Functions.py` | ALPS spline helper functions (Shekhar et al.) |
| `MCoRDS_Test.ipynb` | Original exploratory research notebook |

---

## Dependencies

```bash
pip install numpy pandas matplotlib scipy netCDF4 xarray geopandas haversine
```

> `netCDF4` must be installed separately for `xarray` to read `.nc` files.

---

## Data Requirements

This pipeline requires MCoRDS L1B data from NASA's Operation IceBridge, available from the [NSIDC](https://nsidc.org/data/irmcr1b):

- **NetCDF files** (`.nc`) — MCoRDS L1B amplitude echograms and telemetry
- **Lake inventory** — `Lake_Inventory_22.csv` (Antarctic subglacial lake catalogue)

Expected directory layout:
```
Datasets/
├── MCoRDS/
│   ├── IRMCR1B_<FRAME>.nc
│   └── ...
└── Lake_Inventory_22.csv
```

Update `DATASET_DIR` in the configuration block at the top of `mcords_lake_detection.py` to point to this folder.

### Pre-computed flight data
Running `true_lake()` to label all flight segments against the lake inventory takes 90–450 minutes on a full dataset. The pipeline saves the result to `IRMCR1B_df_lake.csv` on first run and loads it automatically on subsequent runs.

---

## Usage

```python
# Update the path at the top of the script:
DATASET_DIR = Path(r"/path/to/your/Datasets")

# Then run:
python mcords_lake_detection.py
```

The pipeline defaults to a confirmed Lake Vostok overpass (`DEMO_FRAME`). To target a specific coordinate:
```python
frame = acquire_frame(lat, lon, irmcr1b_df)
```

### Output
Two figures are produced:

**Figure 1 — Echogram with spline overlay**
- Grayscale echogram
- Detected bedrock peaks (blue)
- ALPS spline fit (red) with 95% CI (yellow)
- Lake candidate regions (cyan shading)
- First derivative panel below

**Figure 2 — Bedrock amplitude profile**
- 1D amplitude along the detected bedrock horizon
- Gradient (Sobel) of the amplitude profile
- Detected lake boundary edges (red vertical lines)
- Lake candidate regions (cyan shading)

---

## Configuration

All tunable parameters are defined as named constants at the top of `mcords_lake_detection.py`:

| Constant | Default | Description |
|---|---|---|
| `SURFACE_EXCLUDE_SAMPLES` | 250 | Samples masked at top to suppress surface echo |
| `PEAK_PROMINENCE` | 30 | Minimum prominence (dB) for bedrock peak detection |
| `ALPS_SPLINE_DEGREE` | 4 | P-spline degree |
| `ALPS_PENALTY_ORDER` | 2 | P-spline penalty order |
| `FLATNESS_THRESHOLD` | 2.0 | Max \|derivative\| to count a region as flat |
| `CI_PERCENTILE` | 25 | CI widths below this percentile are "confident" |
| `AMPLITUDE_ZSCORE_THRESHOLD` | 1.5 | Amplitude z-score threshold for anomaly detection |
| `MIN_LAKE_WIDTH_TRACES` | 10 | Minimum traces for a candidate region to be kept |
| `SOBEL_GRADIENT_ZSCORE` | 1.5 | Gradient z-score threshold for edge detection |

---

## Acknowledgements

- ALPS spline implementation (`Functions.py`) by Dr. Prashant Shekhar (ERAU)
- MCoRDS data from NASA Operation IceBridge via NSIDC
