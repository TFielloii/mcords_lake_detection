"""
MCoRDS Antarctic Lake Detection - Preprocessing Pipeline
=========================================================
Preprocesses MCoRDS (Multi-Channel Coherent Radar Depth Sounder) L1B data
to identify radar echogram segments that correspond to confirmed subglacial
Antarctic lakes.

Pipeline:
    1. Discover MCoRDS dataset files (.nc and .csv)
    2. Load and prepare the Antarctic lake inventory
    3. Load L1B flight data and label lake-overlapping segments
    4. Extract amplitude echograms for a target flight frame
    5. Isolate bedrock peaks via scipy.signal.find_peaks
    6. Fit an ALPS (Adaptive Lasso P-spline) regression over detected peaks
    7. Visualize the echogram with spline fit and confidence intervals

Dependencies:
    numpy, pandas, matplotlib, scipy, netCDF4, xarray, haversine
    Functions.py  — provides the ALPS helper functions (full_search_nk,
                    Kno_pspline_opt, Basis_Pspline, Penalty_p, Var_bounds,
                    Basis_derv_Pspline) from Prashant et al.

Usage:
    Update DATASET_DIR to your local datasets folder, then run:
        python mcords_lake_detection.py
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import netCDF4 as nc
import xarray as xr
from scipy.signal import find_peaks
import haversine as hs

from Functions import (
    full_search_nk,
    Kno_pspline_opt,
    Basis_Pspline,
    Penalty_p,
    Var_bounds,
    Basis_derv_Pspline,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Update this to wherever your datasets folder is saved.
DATASET_DIR = Path(r"D:\Datasets")
MCORDS_DIR = DATASET_DIR / "MCoRDS"
LAKE_INVENTORY_PATH = DATASET_DIR / "Lake_Inventory_22.csv"

# Path to the pre-computed lake-labelled flight DataFrame.
# If this file doesn't exist, the pipeline will build it from scratch (slow).
SAVED_FLIGHT_DATA_PATH = Path("IRMCR1B_df_lake.csv")

# Peak detection
SURFACE_EXCLUDE_SAMPLES = 250   # Mask this many leading samples to suppress the surface echo
PEAK_PROMINENCE = 30            # Minimum peak prominence required by find_peaks (dB)

# ALPS spline parameters (from Prashant et al.)
ALPS_SPLINE_DEGREE = 4          # p
ALPS_PENALTY_ORDER = 2          # q

# Demo frame — a confirmed Lake Vostok overpass used for development
DEMO_FRAME = "20131127_01_008"

# Lake candidate detection — derivative flatness + amplitude anomaly
FLATNESS_THRESHOLD = 2.0        # Max |first derivative| to consider bedrock flat
CI_PERCENTILE = 25              # CI widths below this percentile are "confident"
AMPLITUDE_ZSCORE_THRESHOLD = 1.5  # Amplitude z-score above this flags a bright reflection
MIN_LAKE_WIDTH_TRACES = 10      # Discard candidate runs shorter than this (likely noise)
AMPLITUDE_ROLLING_WINDOW = 200  # Window size (traces) for rolling baseline computation

# Lake edge detection — 1D Sobel along bedrock horizon
SOBEL_GRADIENT_ZSCORE = 1.5    # Gradient magnitude z-score above this flags a lake edge


# ---------------------------------------------------------------------------
# File Discovery
# ---------------------------------------------------------------------------

def discover_files(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Walk the MCoRDS directory and return DataFrames for CSV and NetCDF files.

    Parameters
    ----------
    root : Path
        Root directory of the MCoRDS dataset.

    Returns
    -------
    csv_df : pd.DataFrame
        Paths of CSV flight files (XML files excluded).
    cdf_df : pd.DataFrame
        Paths of .nc files, with a parsed FRAME identifier column.
    """
    all_files = [
        os.path.join(dirpath, filename)
        for dirpath, _, filenames in os.walk(root)
        for filename in filenames
    ]
    file_df = pd.DataFrame(all_files, columns=["LocalPath"])

    csv_df = file_df[
        file_df["LocalPath"].str.contains("csv")
        & ~file_df["LocalPath"].str.contains("xml")
    ].reset_index(drop=True)

    cdf_df = file_df[
        file_df["LocalPath"].str.contains(r"\.nc")
    ].reset_index(drop=True)
    cdf_df["FRAME"] = cdf_df["LocalPath"].apply(
        lambda x: x.split("IRMCR1B_")[-1].removesuffix(".nc")
    )

    return csv_df, cdf_df


# ---------------------------------------------------------------------------
# Lake Inventory
# ---------------------------------------------------------------------------

def load_lake_inventory(path: Path) -> pd.DataFrame:
    """
    Load and clean the Antarctic lake inventory CSV.

    Missing lengths are set to 0 (conservative: prefer false-negatives
    over false-positives). Lake Vostok's length is filled from a separate
    source. All lengths are converted from metres to kilometres.

    Parameters
    ----------
    path : Path
        Path to the Lake_Inventory_22.csv file.

    Returns
    -------
    pd.DataFrame
        Inventory with columns: lat, lon, length (km), and others.
    """
    inv_df = pd.read_csv(path, engine="python", skipfooter=101).rename(
        columns={
            "Lat.  oN": "lat",
            "Lon. oE": "lon",
            "Length   m": "length",
        }
    )

    inv_df["length"] = inv_df["length"].fillna(0)

    # Lake Vostok length recorded in a secondary source not present in the CSV
    inv_df.at[24, "length"] = 32100

    inv_df["length"] = inv_df["length"].astype(str).str.strip("< ").astype(int) / 1000

    return inv_df


# ---------------------------------------------------------------------------
# Amplitude Extraction
# ---------------------------------------------------------------------------

def acquire_frame(lat: float, lon: float, flight_df: pd.DataFrame) -> str:
    """
    Return the FRAME identifier for a flight that recorded the given coordinate.

    Parameters
    ----------
    lat, lon : float
        Target coordinates (decimal degrees).
    flight_df : pd.DataFrame
        IRMCR1B flight DataFrame with 'lat', 'lon', and 'FRAME' columns.

    Returns
    -------
    str
        FRAME identifier string.

    Raises
    ------
    IndexError
        If no matching coordinates exist in the flight DataFrame.
    """
    matches = flight_df["FRAME"].loc[
        (flight_df["lat"] == lat) & (flight_df["lon"] == lon)
    ]
    if matches.empty:
        raise IndexError(f"No flight record found for coordinates ({lat}, {lon}).")
    return matches.values[0]


def acquire_amp(frame: str, cdf_df: pd.DataFrame) -> np.ndarray:
    """
    Load and return the transposed amplitude matrix for a flight frame.

    The amplitude data is stored as a 2-D matrix in the NetCDF file.
    Transposing it places traces along the horizontal axis and depth samples
    along the vertical axis, which is the standard echogram orientation.

    Parameters
    ----------
    frame : str
        FRAME identifier string.
    cdf_df : pd.DataFrame
        DataFrame of NetCDF file paths with a 'FRAME' column.

    Returns
    -------
    np.ndarray
        2-D amplitude array, shape (n_samples, n_traces).

    Raises
    ------
    FileNotFoundError
        If no NetCDF file is found for the given frame.
    """
    frame = str(frame)
    matching = cdf_df["LocalPath"].loc[cdf_df["FRAME"].str.contains(frame)]
    if matching.empty:
        raise FileNotFoundError(f"No NetCDF file found for frame: {frame}")
    dataset = nc.Dataset(matching.values[0])
    amp_arr = dataset["amplitude"][:].filled(fill_value=1e20)
    return amp_arr.T


# ---------------------------------------------------------------------------
# Flight Data Loading and Lake Labelling
# ---------------------------------------------------------------------------

def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Return the great-circle distance in kilometres between two lat/lon points.

    Parameters
    ----------
    lat1, lon1, lat2, lon2 : float
        Coordinates in decimal degrees.

    Returns
    -------
    float
        Distance in kilometres.
    """
    return hs.haversine([lat1, lon1], [lat2, lon2], unit="km")


def build_flight_dataframe(cdf_df: pd.DataFrame) -> pd.DataFrame:
    """
    Load all MCoRDS L1B NetCDF files and concatenate them into one DataFrame.

    The resulting DataFrame contains key telemetry variables for each recorded
    measurement, plus a 'FRAME' column and a 'lake' column initialised to False.

    Parameters
    ----------
    cdf_df : pd.DataFrame
        DataFrame of NetCDF file paths and FRAME identifiers.

    Returns
    -------
    pd.DataFrame
        Combined flight data with columns: time, Bottom, altitude, heading,
        lat, lon, pitch, roll, Surface, FRAME, lake.
    """
    desired_vars = [
        "time", "Bottom", "altitude", "heading",
        "lat", "lon", "pitch", "roll", "Surface",
    ]
    temp_list = []
    for count, filepath in enumerate(cdf_df["LocalPath"]):
        temp_nc = xr.open_dataset(filepath)
        temp_df = pd.DataFrame({var: temp_nc[var].values for var in desired_vars})
        temp_df["FRAME"] = cdf_df["FRAME"].iloc[count]
        temp_list.append(temp_df)

    flight_df = pd.concat(temp_list, axis=0, ignore_index=True)
    flight_df["lake"] = False
    return flight_df


def true_lake(df: pd.DataFrame, inv_df: pd.DataFrame) -> pd.DataFrame:
    """
    Label flight records that pass directly over a confirmed subglacial lake.

    A flight point is labelled True if its haversine distance to any lake
    centre in the inventory is within half that lake's recorded length.

    Parameters
    ----------
    df : pd.DataFrame
        Flight DataFrame with 'lat', 'lon', and 'lake' columns.
    inv_df : pd.DataFrame
        Lake inventory DataFrame with 'lat', 'lon', and 'length' columns.

    Returns
    -------
    pd.DataFrame
        Flight DataFrame with the 'lake' column updated.

    Notes
    -----
    This is an O(n*m) operation. For large datasets it can take 90–450 minutes.
    Save the result to SAVED_FLIGHT_DATA_PATH to avoid recomputing.
    """
    for i in range(df.shape[0]):
        for j in range(inv_df.shape[0]):
            dist = haversine(
                df["lat"].iloc[i], df["lon"].iloc[i],
                inv_df["lat"].iloc[j], inv_df["lon"].iloc[j],
            )
            if int(dist) <= int(inv_df["length"].iloc[j]) / 2:
                df.at[i, "lake"] = True
    return df


def load_or_build_flight_data(
    cdf_df: pd.DataFrame, inv_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Return the lake-labelled flight DataFrame, building it if necessary.

    Loads from SAVED_FLIGHT_DATA_PATH if it exists. Otherwise, builds the
    DataFrame from the NetCDF files, runs lake labelling, and saves the result
    so it only needs to be computed once.

    Parameters
    ----------
    cdf_df : pd.DataFrame
        DataFrame of NetCDF file paths (only used when rebuilding).
    inv_df : pd.DataFrame
        Lake inventory DataFrame (only used when rebuilding).

    Returns
    -------
    pd.DataFrame
        Lake-labelled flight DataFrame.
    """
    if SAVED_FLIGHT_DATA_PATH.exists():
        return pd.read_csv(SAVED_FLIGHT_DATA_PATH)

    print("Pre-computed flight data not found. Building from scratch (may take hours)...")
    flight_df = build_flight_dataframe(cdf_df)
    flight_df = true_lake(flight_df, inv_df)
    flight_df.to_csv(SAVED_FLIGHT_DATA_PATH, index=False)
    print(f"Saved to {SAVED_FLIGHT_DATA_PATH}")
    return flight_df


# ---------------------------------------------------------------------------
# Peak Detection
# ---------------------------------------------------------------------------

def detect_bedrock_peaks(
    amp_df: pd.DataFrame,
    surface_exclude: int = SURFACE_EXCLUDE_SAMPLES,
    prominence: float = PEAK_PROMINENCE,
) -> tuple[pd.DataFrame, list]:
    """
    Detect the bedrock return peak in each trace of an amplitude echogram.

    Masks the leading `surface_exclude` samples to suppress the surface echo,
    then applies scipy's find_peaks. The deepest (last) prominent peak is
    taken as the bedrock interface, since it appears lowest in the ice column.

    Parameters
    ----------
    amp_df : pd.DataFrame
        Amplitude matrix — rows are depth samples, columns are traces.
    surface_exclude : int
        Number of leading samples to null out (suppresses surface echo).
    prominence : float
        Minimum peak prominence in dB required by find_peaks.

    Returns
    -------
    peaks_df : pd.DataFrame
        'x' (sample index) and 'y' (amplitude) for each trace.
        NaN where no peak was found.
    peaks_list : list
        Raw peak amplitude values (None where no peak was found),
        used as input to the spline fitter.
    """
    results = []
    peaks_list = []

    for col in amp_df.columns:
        trace = amp_df[col].copy()
        trace.iloc[:surface_exclude] = np.nan
        valid_trace = trace.dropna()
        peaks, _ = find_peaks(valid_trace, prominence=prominence)

        if len(peaks) == 0:
            results.append({"x": np.nan, "y": np.nan})
            peaks_list.append(None)
        else:
            # peaks are positional indices into valid_trace, not the original trace.
            # Use the pandas index to map back to the true depth sample position.
            peak_idx = valid_trace.index[peaks[-1]]
            results.append({"x": peak_idx, "y": amp_df[col].iloc[peak_idx]})
            peaks_list.append(amp_df[col].iloc[peak_idx])

    return pd.DataFrame(results), peaks_list


# ---------------------------------------------------------------------------
# ALPS Spline Regression
# ---------------------------------------------------------------------------

def alps_spline(x, y) -> list:
    """
    Fit an ALPS (Adaptive Lasso P-spline) regression to the detected peaks.

    Implements the algorithm from Prashant et al. Returns both the spline
    mean prediction and its first derivative, each with 95% confidence
    intervals derived from the model variance.

    Parameters
    ----------
    x : array-like
        Trace indices (horizontal position along the flight path).
    y : array-like
        Detected bedrock sample indices (depth positions).

    Returns
    -------
    list
        [x_pred, y_pred, deriv_pred, ci_min, ci_max, deriv_ci_min, deriv_ci_max]

        x_pred          : input x values
        y_pred          : spline-fitted bedrock depth
        deriv_pred      : first derivative of the spline
        ci_min/max      : 95% confidence interval bounds on the fit
        deriv_ci_min/max: 95% CI bounds on the first derivative
    """
    data = np.column_stack([np.asarray(x), np.asarray(y)])

    p = ALPS_SPLINE_DEGREE
    q = ALPS_PENALTY_ORDER

    n, lamb, sigmasq = full_search_nk(data, p, q)
    c = n + p
    U = Kno_pspline_opt(data, p, n)
    B = Basis_Pspline(n, p, U, data[:, 0])
    P = Penalty_p(q, c)
    theta = np.linalg.solve(B.T @ B + lamb * P, B.T @ data[:, 1].reshape(-1, 1))

    x_pred = x
    # B was already computed at data[:, 0] above — reuse it rather than recomputing.
    y_pred = B @ theta
    std_t, _ = Var_bounds(data, B, B, theta, P, lamb)

    B_pred_deriv = Basis_derv_Pspline(n, p, U, data[:, 0])
    y_deriv = B_pred_deriv @ theta
    std_t_deriv, _ = Var_bounds(data, B_pred_deriv, B, theta, P, lamb)

    return [
        x_pred,
        y_pred,
        y_deriv,
        y_pred.flatten() - std_t,
        y_pred.flatten() + std_t,
        y_deriv.flatten() + std_t_deriv,
        y_deriv.flatten() - std_t_deriv,
    ]


# ---------------------------------------------------------------------------
# Lake Candidate Detection — Derivative Flatness + Amplitude Anomaly
# ---------------------------------------------------------------------------

def detect_lake_candidates(
    spline_df: pd.DataFrame,
    spline_samples: list,
    peaks_df: pd.DataFrame,
    flatness_threshold: float = FLATNESS_THRESHOLD,
    ci_percentile: float = CI_PERCENTILE,
    amplitude_zscore_threshold: float = AMPLITUDE_ZSCORE_THRESHOLD,
    min_width: int = MIN_LAKE_WIDTH_TRACES,
    rolling_window: int = AMPLITUDE_ROLLING_WINDOW,
) -> pd.DataFrame:
    """
    Identify candidate subglacial lake regions using the ALPS spline output.

    A region is flagged as a candidate if it satisfies all three of:
      1. Flat bedrock    — |first derivative| < flatness_threshold
      2. Confident fit   — derivative CI width below ci_percentile
      3. Bright return   — bedrock amplitude z-score above amplitude_zscore_threshold

    The amplitude z-score is computed relative to a rolling median/std along
    the flight path, so local brightness variations don't mask lake signals.
    Short isolated runs (< min_width traces) are discarded as noise.

    Parameters
    ----------
    spline_df : pd.DataFrame
        Contains 'x' column (trace indices where spline was fit).
    spline_samples : list
        Output of alps_spline().
    peaks_df : pd.DataFrame
        Output of detect_bedrock_peaks(). Must contain 'y' (bedrock amplitude).
    flatness_threshold : float
        Max |derivative| to count as flat.
    ci_percentile : float
        CI widths below this percentile (0–100) are considered confident.
    amplitude_zscore_threshold : float
        Minimum amplitude z-score to flag a region as anomalously bright.
    min_width : int
        Minimum contiguous traces required to keep a candidate region.
    rolling_window : int
        Window size for the rolling baseline used in z-score computation.

    Returns
    -------
    pd.DataFrame
        One row per trace in spline_df with columns: trace, derivative,
        ci_width, amplitude, amp_zscore, is_flat, is_confident, is_bright,
        is_candidate.
    """
    derivative = spline_samples[2].flatten()
    ci_min = spline_samples[5]
    ci_max = spline_samples[6]
    ci_width = np.abs(ci_min - ci_max)

    # Bedrock amplitude at each trace index that was passed to the spline
    spline_traces = spline_df["x"].values.astype(int)
    amplitudes = peaks_df["y"].values[spline_traces].astype(float)

    # Amplitude anomaly: z-score vs. a rolling median baseline along the flight
    amp_series = pd.Series(amplitudes)
    rolling_median = amp_series.rolling(rolling_window, min_periods=1, center=True).median()
    rolling_std = amp_series.rolling(rolling_window, min_periods=1, center=True).std().fillna(1.0)
    amp_zscore = (amp_series - rolling_median) / rolling_std

    # Individual condition masks
    is_flat = np.abs(derivative) < flatness_threshold
    ci_cutoff = np.nanpercentile(ci_width, ci_percentile)
    is_confident = ci_width < ci_cutoff
    is_bright = amp_zscore.values > amplitude_zscore_threshold

    # Combined mask, then drop runs too short to be a real lake
    raw_candidate = is_flat & is_confident & is_bright
    is_candidate = _filter_short_runs(raw_candidate, min_width)

    result = pd.DataFrame({
        "trace": spline_traces,
        "derivative": derivative,
        "ci_width": ci_width,
        "amplitude": amplitudes,
        "amp_zscore": amp_zscore.values,
        "is_flat": is_flat,
        "is_confident": is_confident,
        "is_bright": is_bright,
        "is_candidate": is_candidate,
    })

    n_candidates = int(is_candidate.sum())
    n_regions = _count_runs(is_candidate)
    print(f"  Lake candidates: {n_candidates} traces across {n_regions} region(s).")
    return result


def _filter_short_runs(mask: np.ndarray, min_width: int) -> np.ndarray:
    """Return a copy of mask with any True run shorter than min_width zeroed out."""
    out = mask.copy().astype(bool)
    in_run, run_start = False, 0
    for i, val in enumerate(mask):
        if val and not in_run:
            in_run, run_start = True, i
        elif not val and in_run:
            if i - run_start < min_width:
                out[run_start:i] = False
            in_run = False
    if in_run and len(mask) - run_start < min_width:
        out[run_start:] = False
    return out


def _count_runs(mask: np.ndarray) -> int:
    """Count contiguous True runs in a boolean array."""
    count, in_run = 0, False
    for val in mask:
        if val and not in_run:
            count += 1
            in_run = True
        elif not val:
            in_run = False
    return count


# ---------------------------------------------------------------------------
# Lake Edge Detection — 1D Sobel along Bedrock Horizon
# ---------------------------------------------------------------------------

def detect_lake_edges_sobel(
    peaks_df: pd.DataFrame,
    gradient_zscore_threshold: float = SOBEL_GRADIENT_ZSCORE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find subglacial lake boundaries using a 1D gradient along the bedrock.

    Extracts the bedrock amplitude at each detected peak, then applies
    np.gradient along the flight path (equivalent to a 1D Sobel filter).
    Subglacial lakes cause an abrupt jump in bedrock brightness at entry and
    exit — these appear as large-magnitude gradient values.

    NaN traces (where no peak was detected) are linearly interpolated before
    the gradient is computed so there are no discontinuities, then masked
    back out in the result.

    Parameters
    ----------
    peaks_df : pd.DataFrame
        Output of detect_bedrock_peaks(). Uses 'y' (bedrock amplitude).
    gradient_zscore_threshold : float
        Gradient magnitudes above this many standard deviations from the
        mean are flagged as lake boundary edges.

    Returns
    -------
    amplitude_profile : np.ndarray
        Bedrock amplitude at every trace (NaN where no peak was found).
    gradient : np.ndarray
        1D gradient of the amplitude profile along the flight path.
    edge_indices : np.ndarray
        Trace indices where gradient magnitude exceeds the threshold.
    """
    amplitude_profile = peaks_df["y"].values.astype(float)
    valid_mask = ~np.isnan(amplitude_profile)

    if valid_mask.sum() < 2:
        raise ValueError("Too few detected peaks to compute a bedrock gradient.")

    # Interpolate NaN gaps so the gradient has no artificial discontinuities
    x_all = np.arange(len(amplitude_profile))
    amplitude_interp = np.interp(x_all, x_all[valid_mask], amplitude_profile[valid_mask])

    gradient = np.gradient(amplitude_interp)

    # Restore NaN at positions where no peak was originally found
    gradient[~valid_mask] = np.nan

    # Flag edges: gradient magnitude more than N std devs from the mean
    grad_mean = np.nanmean(gradient)
    grad_std = np.nanstd(gradient)
    edge_indices = np.where(
        np.abs(gradient - grad_mean) > gradient_zscore_threshold * grad_std
    )[0]

    print(f"  Sobel edges detected: {len(edge_indices)} potential lake boundaries.")
    return amplitude_profile, gradient, edge_indices


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_echogram_with_spline(
    amp_df: pd.DataFrame,
    peaks_df: pd.DataFrame,
    spline_df: pd.DataFrame,
    spline_samples: list,
    lake_candidates: pd.DataFrame | None = None,
) -> None:
    """
    Plot an echogram with the detected bedrock layer and ALPS spline overlay.

    Top panel: echogram (grayscale), detected bedrock peaks (blue),
               ALPS spline fit (red), 95% confidence interval (yellow),
               and optional lake candidate regions (cyan shading).
    Bottom panel: first derivative of the spline with its 95% CI.

    Parameters
    ----------
    amp_df : pd.DataFrame
        Amplitude matrix (rows=depth samples, cols=traces).
    peaks_df : pd.DataFrame
        Output of detect_bedrock_peaks(); must contain an 'x' column.
    spline_df : pd.DataFrame
        Spline input DataFrame; must contain an 'x' column.
    spline_samples : list
        Output of alps_spline().
    lake_candidates : pd.DataFrame or None
        Output of detect_lake_candidates(). If provided, traces where
        is_candidate=True are highlighted with cyan vertical shading.
    """
    fig, (ax, ax2) = plt.subplots(
        nrows=2,
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1]},
        figsize=(12, 14),
    )

    ax.imshow(amp_df, cmap="Greys", aspect="auto")
    ax.plot(spline_df["x"], spline_samples[1], c="r", linewidth=2, label="ALPS Spline Bedrock")
    ax.plot(
        range(peaks_df.shape[0]), peaks_df["x"],
        c="b", linewidth=1, alpha=0.7, label="Detected Bedrock Peaks",
    )
    ax.fill_between(
        spline_df["x"], spline_samples[3], spline_samples[4],
        color="y", alpha=0.5, label="95% Confidence Interval",
    )

    # Shade candidate lake regions as cyan vertical bands
    if lake_candidates is not None:
        _shade_candidate_regions(ax, lake_candidates)
        _shade_candidate_regions(ax2, lake_candidates)
        # Add a proxy artist so the legend entry appears once
        ax.legend(
            handles=ax.get_legend_handles_labels()[0] + [Patch(color="cyan", alpha=0.3, label="Lake Candidate")],
            loc="best",
        )
    else:
        ax.legend(loc="best")

    ax.set_ylabel("Depth (Return Signal Sample Index)", fontsize=18, labelpad=12)
    ax.grid(axis="x")

    ax2.plot(spline_df["x"], spline_samples[2], c="g", label="First Derivative")
    ax2.fill_between(
        spline_samples[0], spline_samples[5], spline_samples[6],
        color="y", alpha=0.5, label="First Derivative 95% CI",
    )
    ax2.set_ylim(-20, 20)
    ax2.set_xlabel("Measurement Index Along Flight Path", fontsize=18, labelpad=12)
    ax2.set_ylabel("Spline Derivative", fontsize=16, labelpad=12)
    ax2.legend(loc="best")
    ax2.grid(axis="x")

    # Shared vertical grid lines across both panels
    ax3 = fig.add_subplot(111, zorder=-1)
    for spine in ax3.spines.values():
        spine.set_visible(False)
    ax3.tick_params(labelleft=False, labelbottom=False, left=False, right=False)
    ax3.get_shared_x_axes().join(ax3, ax)
    ax3.grid(axis="x")

    plt.suptitle("MCoRDS Echogram — Bedrock Detection via ALPS Spline", fontsize=20)
    plt.tight_layout()
    plt.show()


def _shade_candidate_regions(ax: plt.Axes, lake_candidates: pd.DataFrame) -> None:
    """Add cyan axvspan shading for every contiguous lake candidate run."""
    traces = lake_candidates["trace"].values
    flags = lake_candidates["is_candidate"].values
    in_region, region_start = False, 0
    for i, (trace, flag) in enumerate(zip(traces, flags)):
        if flag and not in_region:
            in_region, region_start = True, trace
        elif not flag and in_region:
            ax.axvspan(region_start, traces[i - 1], color="cyan", alpha=0.3)
            in_region = False
    if in_region:
        ax.axvspan(region_start, traces[-1], color="cyan", alpha=0.3)


def plot_bedrock_profile(
    amplitude_profile: np.ndarray,
    gradient: np.ndarray,
    edge_indices: np.ndarray,
    lake_candidates: pd.DataFrame | None = None,
) -> None:
    """
    Plot the 1D bedrock amplitude profile and its gradient along the flight path.

    Top panel: amplitude at the detected bedrock horizon, with vertical lines
               at detected lake edges and optional cyan shading for candidates.
    Bottom panel: 1D gradient (Sobel) of the amplitude profile, with the
                  edge threshold shown as horizontal dashed lines.

    Parameters
    ----------
    amplitude_profile : np.ndarray
        Bedrock amplitude per trace, as returned by detect_lake_edges_sobel().
    gradient : np.ndarray
        1D gradient of the amplitude profile.
    edge_indices : np.ndarray
        Trace indices of detected lake edges.
    lake_candidates : pd.DataFrame or None
        Output of detect_lake_candidates(). If provided, candidate regions
        are shown as cyan shading on both panels.
    """
    fig, (ax, ax2) = plt.subplots(nrows=2, sharex=True, figsize=(14, 6))

    ax.plot(amplitude_profile, c="k", linewidth=1, label="Bedrock Amplitude")
    for idx in edge_indices:
        ax.axvline(idx, color="r", linewidth=0.8, alpha=0.7)
    # Single legend entry for all edge lines
    if len(edge_indices):
        ax.legend(
            handles=ax.get_legend_handles_labels()[0]
                    + [Line2D([0], [0], color="r", alpha=0.7, label="Detected Lake Edge")],
            loc="best",
        )
    else:
        ax.legend(loc="best")
    ax.set_ylabel("Amplitude at Bedrock (dB)", fontsize=14, labelpad=10)
    ax.grid(axis="x")

    ax2.plot(gradient, c="purple", linewidth=1, label="Amplitude Gradient")
    grad_mean = np.nanmean(gradient)
    grad_std = np.nanstd(gradient)
    threshold = SOBEL_GRADIENT_ZSCORE * grad_std
    ax2.axhline(grad_mean + threshold, color="r", linestyle="--", linewidth=1, label="Edge threshold")
    ax2.axhline(grad_mean - threshold, color="r", linestyle="--", linewidth=1)
    ax2.set_xlabel("Measurement Index Along Flight Path", fontsize=14, labelpad=10)
    ax2.set_ylabel("Amplitude Gradient", fontsize=14, labelpad=10)
    ax2.legend(loc="best")
    ax2.grid(axis="x")

    if lake_candidates is not None:
        _shade_candidate_regions(ax, lake_candidates)
        _shade_candidate_regions(ax2, lake_candidates)

    fig.suptitle("Bedrock Amplitude Profile — 1D Sobel Lake Edge Detection", fontsize=16)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    # --- 1. File discovery ---
    print("Discovering dataset files...")
    csv_df, cdf_df = discover_files(MCORDS_DIR)
    print(f"  Found {len(csv_df)} CSV files and {len(cdf_df)} NetCDF files.")

    # --- 2. Lake inventory ---
    print("Loading lake inventory...")
    inv_df = load_lake_inventory(LAKE_INVENTORY_PATH)
    print(f"  {len(inv_df)} lakes loaded.")

    # --- 3. Flight data ---
    print("Loading flight data...")
    irmcr1b_df = load_or_build_flight_data(cdf_df, inv_df)
    print("  Lake label distribution:")
    print(f"  {irmcr1b_df['lake'].value_counts().to_string()}")

    # --- 4. Load echogram ---
    # DEMO_FRAME is a confirmed Lake Vostok overpass.
    # To target a specific coordinate instead:
    #   frame = acquire_frame(lat, lon, irmcr1b_df)
    print(f"\nLoading amplitude data for frame: {DEMO_FRAME}")
    amp_arr = acquire_amp(DEMO_FRAME, cdf_df)
    amp_df = pd.DataFrame(amp_arr)
    print(f"  Echogram shape: {amp_df.shape}  (depth samples x traces)")

    # --- 5. Bedrock peak detection ---
    print("Detecting bedrock peaks...")
    peaks_df, peaks_list = detect_bedrock_peaks(amp_df)
    n_detected = peaks_df["x"].notna().sum()
    print(
        f"  Peaks found in {n_detected}/{len(peaks_df)} traces "
        f"({100 * n_detected / len(peaks_df):.1f}%)"
    )

    # --- 6. Build spline input ---
    spline_df = pd.DataFrame({
        "x": range(len(peaks_list)),
        "y": peaks_df["x"],
    }).dropna(subset=["y"])
    print(f"  {len(spline_df)} valid peaks passed to spline fitter.")

    # --- 7. ALPS spline regression ---
    # NOTE: This can take ~90 minutes on a full echogram.
    print("Fitting ALPS spline (this may take a while)...")
    spline_samples = alps_spline(spline_df["x"], spline_df["y"])

    # --- 8. Lake candidate detection (derivative flatness + amplitude anomaly) ---
    print("Detecting lake candidates from spline output...")
    lake_candidates = detect_lake_candidates(spline_df, spline_samples, peaks_df)

    # --- 9. Lake edge detection (1D Sobel along bedrock horizon) ---
    print("Running 1D Sobel along bedrock horizon...")
    amplitude_profile, gradient, edge_indices = detect_lake_edges_sobel(peaks_df)

    # --- 10. Visualize ---
    print("Plotting results...")
    plot_echogram_with_spline(amp_df, peaks_df, spline_df, spline_samples, lake_candidates)
    plot_bedrock_profile(amplitude_profile, gradient, edge_indices, lake_candidates)


if __name__ == "__main__":
    main()
