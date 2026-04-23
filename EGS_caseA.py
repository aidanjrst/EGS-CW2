"""
egs_caseA.py
============
All in one pipeline for the EGS Coursework Case A, with the EV extension.
Manages PV generation, household load, battery storage, grid import/export
under time varying tariffs, and an electric vehicle charging requirement.

Pipeline stages
---------------
1. Auto discover the two input CSVs (main timeseries and EV events).
2. Load and validate the data; build the EV daily schedule.
3. Run two dispatch strategies:
     Strategy A: Tariff aware heuristic (rule based, peak / shoulder / off peak zones)
     Strategy B: Cost optimal LP (CVXPY, perfect foresight)
   Both handle the EV as an additional deadline constrained load.
4. Run 13 or 14 independent verification checks per strategy
   (power balance at the bus, SOC bounds, SOC dynamics, power limits,
    non negativity, terminal SOC, EV session energy delivery, EV away timesteps,
    EV power rating, V2H compliance, and a cost cross check for the LP).
5. Compute KPIs: energy breakdown (kWh) including EV, cost breakdown (GBP),
   self consumption ratio, self sufficiency ratio, SOC stats, EV totals.
6. Produce seven figures with a unified palette, font, and resolution, and
   write the full dispatch timeseries plus a summary table to CSV.

EV extension details
--------------------
    Schedule   : departs every day at 08:30, returns every day at 18:00.
                 In 30 minute slots: EV not home during slots 17 to 35
                 (08:30 to 18:00), home otherwise.
    Requirement: the required_energy_kwh column of caseA_ev_events.csv,
                 read once per simulated day. Each day's requirement must be
                 delivered within the charging window ending at 08:30 of that
                 day (i.e. previous evening + early morning).
    V2H        : disabled by default (battery cannot discharge to the EV).
    Discretisation rule: EV is considered home in slot t if the slot
                         midpoint falls inside the home window.

Run from anywhere (the script finds its own folder, the CSVs, and writes to
a sibling "outputs" folder):
    python egs_caseA.py

Dependencies: numpy, pandas, matplotlib, cvxpy (with ecos, scs, or clarabel).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

try:
    import cvxpy as cp
    _HAS_CVXPY = True
except ImportError:
    _HAS_CVXPY = False


# =========================================================================
# Section 1: CONFIGURATION
# =========================================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# Battery defaults from the coursework brief.
BATT_CAPACITY_KWH = 5.0
BATT_P_CH_MAX_KW = 2.5
BATT_P_DIS_MAX_KW = 2.5
BATT_ETA_CH = 0.95
BATT_ETA_DIS = 0.95
BATT_SOC_INIT_FRAC = 0.5
GRID_CHARGING_ALLOWED = True

# Simulation.
DT_HOURS = 0.5
ENFORCE_TERMINAL_SOC = True
VERIFY_TOLERANCE = 1e-6

# EV extension.
EV_ENABLED = True
EV_DEPART_HHMM = (8, 30)          # departs daily at 08:30
EV_ARRIVE_HHMM = (18, 0)          # returns daily at 18:00
V2H_ALLOWED = False               # battery discharge into EV disabled
EV_MAX_POWER_KW_DEFAULT = 7.4     # used only if CSV lacks the column

# LP solver preference (first that succeeds wins).
LP_SOLVERS = ("ECOS", "SCS", "CLARABEL")

# Path auto discovery. Order matters: first existing candidate is used.
CSV_CANDIDATES = [
    SCRIPT_DIR / "caseA_smart_home_30min_summer.csv",
    SCRIPT_DIR / "Data Sets" / "caseA_smart_home_30min_summer.csv",
    SCRIPT_DIR.parent / "Data Sets" / "caseA_smart_home_30min_summer.csv",
    SCRIPT_DIR.parent / "data" / "caseA_smart_home_30min_summer.csv",
]
EV_CSV_CANDIDATES = [
    SCRIPT_DIR / "caseA_ev_events.csv",
    SCRIPT_DIR / "Data Sets" / "caseA_ev_events.csv",
    SCRIPT_DIR.parent / "Data Sets" / "caseA_ev_events.csv",
    SCRIPT_DIR.parent / "data" / "caseA_ev_events.csv",
]

# All outputs go in a sibling folder of the script directory.
# For the intended layout (script lives in CW 2/files/), outputs land in CW 2/outputs/.
OUTPUT_DIR = SCRIPT_DIR.parent / "outputs"

# Day index plotted in the single day dispatch figure (0 based).
SAMPLE_DAY = 4
# Number of days shown in the dedicated EV profile figure.
EV_FIG_DAYS = 7


# =========================================================================
# Section 2: UNIFIED STYLING
# =========================================================================
# Single palette so that roles (PV, load, battery, grid, tariff, EV) are
# visually identifiable at a glance across every figure in the report.

COLORS = {
    # Physical quantities
    "pv":         "#F4A100",   # amber
    "load":       "#1F4E79",   # deep navy
    "import":     "#C0392B",   # red
    "export":     "#2E8B57",   # green
    "batt_ch":    "#7B4FB8",   # purple
    "batt_dis":   "#E91E63",   # pink
    "tariff":     "#555555",   # neutral grey
    "soc":        "#0B7285",   # teal

    # EV colours
    "ev":         "#00897B",   # dark teal, EV total
    "ev_from_pv": "#26A69A",   # light teal (PV to EV)
    "ev_from_grid": "#FF7043", # orange red (grid to EV)
    "ev_target":  "#444444",   # target / deadline overlay
    "ev_away":    "#EEEEEE",   # background shading when EV away

    # Strategies
    "strat_heur": "#0B7285",   # teal
    "strat_lp":   "#E67E22",   # orange

    # UI
    "bound":      "#222222",
    "zero":       "#000000",
    "axislight":  "#888888",
    "neutral":    "#444444",
}

FIGSIZE_WIDE = (12.0, 5.2)           # extra height to accommodate top legend
FIGSIZE_PANEL = (12.0, 9.2)
FIGSIZE_BAR = (11.0, 5.4)
FIGSIZE_EV = (12.0, 8.2)
SAVE_DPI = 200


def apply_style() -> None:
    """Install global matplotlib defaults. Called once from main()."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": SAVE_DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,

        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "semibold",
        "axes.titlepad": 10,
        "axes.labelsize": 11,
        "axes.labelweight": "regular",
        "axes.labelpad": 6,

        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": COLORS["axislight"],
        "axes.linewidth": 0.9,

        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#cfcfcf",
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.55,

        "legend.frameon": False,
        "legend.fontsize": 9.5,

        "lines.linewidth": 1.7,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "xtick.color": COLORS["axislight"],
        "ytick.color": COLORS["axislight"],

        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
    })


# =========================================================================
# Section 3: DATA LOADER
# =========================================================================

_COLUMN_HINTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("timestamp",                 ("timestamp", "datetime", "time", "date")),
    ("pv_kw",                     ("pv", "solar", "generation")),
    ("load_kw",                   ("base_load", "load", "demand")),
    ("import_tariff_gbp_per_kwh", ("import_tariff", "import", "buy", "tariff_in", "tariff")),
    ("export_price_gbp_per_kwh",  ("export_price", "export", "sell", "feed_in", "feedin")),
    ("temp_c",                    ("ambient", "temperature", "temp")),
)


@dataclass
class CaseAData:
    timestamp: pd.DatetimeIndex
    pv_kw: np.ndarray
    load_kw: np.ndarray
    import_tariff: np.ndarray          # GBP / kWh
    export_price: np.ndarray           # GBP / kWh
    temp_c: np.ndarray
    dt_hours: float

    @property
    def n_steps(self) -> int:
        return len(self.pv_kw)

    @property
    def horizon_hours(self) -> float:
        return self.n_steps * self.dt_hours


def _detect_column(columns, keywords):
    for col in columns:
        norm = col.strip().lower().replace(" ", "_").replace("-", "_")
        for kw in keywords:
            if kw in norm:
                return col
    return None


def find_file(candidates: List[Path], label: str) -> Path:
    for cand in candidates:
        if cand.exists():
            return cand
    searched = "\n    ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find {label}. Checked:\n    {searched}\n"
        f"Add the location to the relevant *_CANDIDATES list at the top of egs_caseA.py."
    )


def load_case_a(csv_path: Path, dt_hours: float = DT_HOURS, verbose: bool = True) -> CaseAData:
    df = pd.read_csv(csv_path)

    mapping: Dict[str, str] = {}
    for std_name, keywords in _COLUMN_HINTS:
        col = _detect_column(df.columns, keywords)
        if col is not None:
            mapping[std_name] = col

    if verbose:
        print(f"[load] Main CSV: {csv_path}")
        print("[load] Detected column mapping:")
        for k, v in mapping.items():
            print(f"    {k:<35s} <- {v}")

    if "timestamp" in mapping:
        timestamp = pd.to_datetime(df[mapping["timestamp"]])
    else:
        timestamp = pd.date_range("2024-06-01", periods=len(df),
                                  freq=f"{int(dt_hours * 60)}min")

    def col(name: str) -> np.ndarray:
        if name not in mapping:
            raise KeyError(f"Required column '{name}' not found in CSV. "
                           "Rename the column or edit _COLUMN_HINTS.")
        return df[mapping[name]].to_numpy(dtype=float)

    data = CaseAData(
        timestamp=pd.DatetimeIndex(timestamp),
        pv_kw=col("pv_kw"),
        load_kw=col("load_kw"),
        import_tariff=col("import_tariff_gbp_per_kwh"),
        export_price=col("export_price_gbp_per_kwh"),
        temp_c=col("temp_c") if "temp_c" in mapping else np.zeros(len(df)),
        dt_hours=dt_hours,
    )

    assert np.all(data.pv_kw >= -1e-9), "PV must be non negative"
    assert np.all(data.load_kw >= -1e-9), "Load must be non negative"
    assert np.all(data.import_tariff >= -1e-9), "Import tariff must be non negative"
    if np.any(data.export_price < 0):
        print("[load] NOTE: some export prices are negative (curtailment signal).")

    if verbose:
        print(f"[load] Loaded {data.n_steps} timesteps "
              f"({data.horizon_hours:.1f} h at dt = {dt_hours} h)")
    return data


# =========================================================================
# Section 3b: EV SCHEDULE LOADER
# =========================================================================
# The EV CSV has one row per charging session (one per day) with fully
# variable arrival and departure timestamps read directly from the file.
# Each row's arrival_time and departure_time define the home window for that
# session; the required energy must be delivered within that window.
# The midpoint rule is used for slot discretisation throughout.

_EV_COLUMN_HINTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("arrival_time",          ("arrival", "arrive", "return")),
    ("departure_time",        ("departure", "depart", "leave")),
    ("required_energy_kwh",   ("required_energy", "required_kwh", "energy_required",
                               "required", "kwh_required")),
    ("max_charge_power_kw",   ("max_charge_power", "max_power", "charge_power", "power_max")),
    ("date",                  ("date", "day")),
)


@dataclass
class EVSchedule:
    ev_home: np.ndarray          # shape (T,), bool; True where EV is at home
    sessions: List[Tuple[int, int, float, float]]
    # Each session tuple is (start_idx_inclusive, end_idx_inclusive,
    #                        required_kwh, max_power_kw)
    global_max_power_kw: float
    events_df: pd.DataFrame      # raw parsed events
    # dep_slot_in_day / arr_slot_in_day removed: times are now per-session
    # variable values from the CSV, stored implicitly in each session's
    # start/end slot indices.


def load_ev_events(verbose: bool = True) -> pd.DataFrame:
    """
    Load caseA_ev_events.csv, returning a DataFrame with per-session variable
    arrival and departure timestamps alongside energy and power requirements.
    """
    path = find_file(EV_CSV_CANDIDATES, "caseA_ev_events.csv")
    df = pd.read_csv(path)

    mapping = {}
    for std_name, keywords in _EV_COLUMN_HINTS:
        col = _detect_column(df.columns, keywords)
        if col is not None:
            mapping[std_name] = col

    if verbose:
        print(f"[ev] Events CSV: {path}")
        print("[ev] Detected column mapping:")
        for k, v in mapping.items():
            print(f"    {k:<28s} <- {v}")

    if "required_energy_kwh" not in mapping:
        raise KeyError(
            "required_energy_kwh column not found in EV events CSV. "
            "Rename the column or edit _EV_COLUMN_HINTS."
        )
    for col_name in ("arrival_time", "departure_time"):
        if col_name not in mapping:
            raise KeyError(
                f"{col_name} column not found in EV events CSV. "
                "The CSV must have per-row variable arrival and departure timestamps."
            )

    out = pd.DataFrame()
    out["arrival_time"]        = pd.to_datetime(df[mapping["arrival_time"]])
    out["departure_time"]      = pd.to_datetime(df[mapping["departure_time"]])
    out["required_energy_kwh"] = df[mapping["required_energy_kwh"]].to_numpy(dtype=float)
    if "max_charge_power_kw" in mapping:
        out["max_charge_power_kw"] = df[mapping["max_charge_power_kw"]].to_numpy(dtype=float)
    else:
        print(f"[ev] max_charge_power_kw not found, using default "
              f"{EV_MAX_POWER_KW_DEFAULT} kW for all events")
        out["max_charge_power_kw"] = EV_MAX_POWER_KW_DEFAULT

    assert (out["departure_time"] > out["arrival_time"]).all(),         "Each departure_time must be strictly after its arrival_time"
    assert np.all(out["required_energy_kwh"].values >= -1e-9)
    assert np.all(out["max_charge_power_kw"].values > 0)

    if verbose:
        print(f"[ev] Loaded {len(out)} EV events (variable schedule)")
        print(f"     arrival range  : {out['arrival_time'].dt.time.min()} -- "
              f"{out['arrival_time'].dt.time.max()}")
        print(f"     departure range: {out['departure_time'].dt.time.min()} -- "
              f"{out['departure_time'].dt.time.max()}")
        print(f"     required kWh   : min={out['required_energy_kwh'].min():.2f}, "
              f"mean={out['required_energy_kwh'].mean():.2f}, "
              f"max={out['required_energy_kwh'].max():.2f}")
        print(f"     max power kW   : {sorted(out['max_charge_power_kw'].unique().tolist())}")
    return out


def build_ev_schedule(data: CaseAData, events_df: pd.DataFrame) -> EVSchedule:
    """
    Build the per-timestep EV at-home indicator and the list of charging sessions
    using fully variable per-session arrival and departure times from the CSV.

    Discretisation (midpoint rule):
        Slot t is classified as "home" for session i if the slot midpoint
        (t + 0.5) * dt_hours falls within the half-open window
        [arrival_hours_i, departure_hours_i), where times are measured in
        hours elapsed from the start of the simulation.

    A slot may belong to at most one session window (sessions do not overlap
    by construction: each departure is the next morning, each arrival is the
    following evening, with the away period in between).
    Any slot not covered by any session window is treated as "away".

    A feasibility warning is printed if the required energy for a session
    exceeds the maximum deliverable given the number of home slots and the
    per-session power cap.
    """
    T = data.n_steps
    dt = data.dt_hours
    sim_start = data.timestamp[0]

    # Midpoint of each slot in hours elapsed since sim_start
    slot_mid_h = (np.arange(T) + 0.5) * dt

    ev_home = np.zeros(T, dtype=bool)
    sessions: List[Tuple[int, int, float, float]] = []

    for _, row in events_df.iterrows():
        arr_h = (row["arrival_time"] - sim_start).total_seconds() / 3600.0
        dep_h = (row["departure_time"] - sim_start).total_seconds() / 3600.0
        req_kwh = float(row["required_energy_kwh"])
        max_pwr = float(row["max_charge_power_kw"])

        # Slots whose midpoint falls in [arrival, departure)
        mask = (slot_mid_h >= arr_h) & (slot_mid_h < dep_h)
        if not np.any(mask):
            print(f"[ev] WARNING: session {_} has no slots in window "
                  f"[{arr_h:.2f} h, {dep_h:.2f} h) -- skipped")
            continue

        start_idx = int(np.argmax(mask))
        end_idx   = int(T - 1 - np.argmax(mask[::-1]))
        ev_home  |= mask

        # Feasibility check: can required energy be delivered in the window?
        n_slots = end_idx - start_idx + 1
        max_deliverable = n_slots * max_pwr * dt
        if req_kwh > max_deliverable + 1e-6:
            print(f"[ev] WARNING: session {_}: required {req_kwh:.2f} kWh "
                  f"exceeds max deliverable {max_deliverable:.2f} kWh "
                  f"({n_slots} slots @ {max_pwr} kW) -- LP may be infeasible")

        sessions.append((start_idx, end_idx, req_kwh, max_pwr))

    global_max = max((s[3] for s in sessions), default=EV_MAX_POWER_KW_DEFAULT)

    session_lengths = [s[1] - s[0] + 1 for s in sessions]
    print(f"[ev] Built {len(sessions)} sessions from variable schedule")
    print(f"     home fraction  : {ev_home.mean() * 100:.1f}%")
    print(f"     session length : min={min(session_lengths)}, "
          f"mean={np.mean(session_lengths):.1f}, max={max(session_lengths)} slots")
    print(f"     slots {sessions[0][0]}--{sessions[0][1]} "
          f"(arr {events_df['arrival_time'].iloc[0].strftime('%H:%M')}, "
          f"dep {events_df['departure_time'].iloc[0].strftime('%H:%M')})")
    return EVSchedule(
        ev_home=ev_home, sessions=sessions, global_max_power_kw=global_max,
        events_df=events_df,
    )


# =========================================================================
# Section 4: DISPATCH STRATEGIES
# =========================================================================
#
# Shared mathematical model with EV
# ---------------------------------
# Decision flows at each step t (kW, non negative):
#     pv_to_load, pv_to_batt, pv_to_grid, pv_to_ev,
#     grid_to_load, grid_to_batt, grid_to_ev,
#     batt_to_load, batt_to_ev   (batt_to_ev is forced to zero unless V2H_ALLOWED)
#
# Aggregates:
#     p_ch       = pv_to_batt + grid_to_batt
#     p_dis      = batt_to_load + batt_to_ev
#     g_imp      = grid_to_load + grid_to_batt + grid_to_ev
#     g_exp      = pv_to_grid
#     ev_charge  = pv_to_ev + grid_to_ev + batt_to_ev
#
# Constraints:
#     pv_to_load + pv_to_batt + pv_to_grid + pv_to_ev <= pv[t]      (PV cap)
#     pv_to_load + grid_to_load + batt_to_load == load[t]           (load served)
#     p_ch  <= P_ch_max
#     p_dis <= P_dis_max
#     0 <= E[t] <= Emax
#     E[t+1] = E[t] + eta_ch * p_ch * dt - (1 / eta_dis) * p_dis * dt
#     E[0] = E_init; optional E[T] >= E_init
#     ev_charge[t] = 0 when EV is away (ev_home[t] == False)
#     ev_charge[t] <= max_ev_power_s within each session s
#     sum_{t in session s} ev_charge[t] * dt == required_kwh[s]
#     batt_to_ev == 0 if V2H_ALLOWED is False
#
# Objective (LP only):
#     min sum_t dt * (tariff[t] * g_imp[t] - export_price[t] * g_exp[t])

@dataclass
class DispatchResult:
    name: str
    pv_to_load: np.ndarray
    pv_to_batt: np.ndarray
    pv_to_grid: np.ndarray
    pv_to_ev: np.ndarray
    grid_to_load: np.ndarray
    grid_to_batt: np.ndarray
    grid_to_ev: np.ndarray
    batt_to_load: np.ndarray
    batt_to_ev: np.ndarray
    E: np.ndarray                      # SOC trajectory, length T+1
    ev_home: np.ndarray                # bool mask, length T
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def p_ch(self) -> np.ndarray:  return self.pv_to_batt + self.grid_to_batt
    @property
    def p_dis(self) -> np.ndarray: return self.batt_to_load + self.batt_to_ev
    @property
    def g_imp(self) -> np.ndarray: return self.grid_to_load + self.grid_to_batt + self.grid_to_ev
    @property
    def g_exp(self) -> np.ndarray: return self.pv_to_grid
    @property
    def pv_used(self) -> np.ndarray:
        return self.pv_to_load + self.pv_to_batt + self.pv_to_grid + self.pv_to_ev
    @property
    def ev_charge(self) -> np.ndarray:
        return self.pv_to_ev + self.grid_to_ev + self.batt_to_ev


def _zeros_like(n: int) -> np.ndarray:
    return np.zeros(n, dtype=float)


def run_tariff_aware(
    data: CaseAData,
    ev_sched: Optional[EVSchedule],
    peak_quantile: float = 2.0 / 3.0,
    offpeak_quantile: float = 1.0 / 3.0,
    terminal_window_hours: float = 24.0,
) -> DispatchResult:
    """
    Rule based dispatch with peak / shoulder / off peak tariff zones, extended
    for an EV that charges only when home and must meet a daily required
    energy by departure.

    Priority rules per timestep:
      1. PV meets house load first (always free energy).
      2. EV gets next priority for any remaining PV surplus; battery is
         opportunistic but EV has a hard deadline.
      3. In the off peak zone, any remaining EV requirement is topped up from
         the grid. In shoulder and peak zones, grid EV charging happens ONLY
         if the remaining requirement cannot otherwise be met before the
         session deadline (a look-ahead "force charge" flag).
      4. Battery is then dispatched according to the zone:
           peak    : discharge to cover residual load; export leftover PV
           offpeak : charge from PV and grid (subject to limits)
           shoulder: self consume only (PV to battery, no grid charging)
      5. A terminal window (last 24 h) forces off peak behaviour whenever SOC
         is below the initial target, so that E[T] >= E[0] is met.
    """
    T = data.n_steps
    dt = data.dt_hours
    pv = data.pv_kw
    load = data.load_kw
    tariff = data.import_tariff

    tariff_low = float(np.quantile(tariff, offpeak_quantile))
    tariff_high = float(np.quantile(tariff, peak_quantile))
    terminal_window_steps = int(round(terminal_window_hours / dt))

    pv_to_load = _zeros_like(T)
    pv_to_batt = _zeros_like(T)
    pv_to_grid = _zeros_like(T)
    pv_to_ev   = _zeros_like(T)
    grid_to_load = _zeros_like(T)
    grid_to_batt = _zeros_like(T)
    grid_to_ev   = _zeros_like(T)
    batt_to_load = _zeros_like(T)
    batt_to_ev   = _zeros_like(T)   # stays zero because V2H disabled by default
    E = np.zeros(T + 1)
    E[0] = BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC

    Emax = BATT_CAPACITY_KWH
    P_ch_max = BATT_P_CH_MAX_KW
    P_dis_max = BATT_P_DIS_MAX_KW
    e_init = E[0]

    # Build per-timestep EV session lookup
    ev_active = ev_sched is not None and EV_ENABLED
    if ev_active:
        session_of_step = np.full(T, -1, dtype=int)
        for idx, (s, e, _, _) in enumerate(ev_sched.sessions):
            session_of_step[s:e + 1] = idx
        sess_end = np.array([s[1] for s in ev_sched.sessions])
        sess_pwr = np.array([s[3] for s in ev_sched.sessions])
        sess_remaining = np.array([s[2] for s in ev_sched.sessions], dtype=float)
        ev_home_arr = ev_sched.ev_home
    else:
        session_of_step = np.full(T, -1, dtype=int)
        ev_home_arr = np.zeros(T, dtype=bool)

    for t in range(T):
        # --- Step 1: PV meets load ---
        pv_to_load[t] = min(pv[t], load[t])
        pv_surplus = pv[t] - pv_to_load[t]
        residual_load = load[t] - pv_to_load[t]

        # --- Step 2: Zone classification (with terminal SOC override) ---
        if tariff[t] >= tariff_high:
            zone = "peak"
        elif tariff[t] <= tariff_low:
            zone = "offpeak"
        else:
            zone = "shoulder"

        in_terminal_window = (T - t) <= terminal_window_steps
        if ENFORCE_TERMINAL_SOC and in_terminal_window and E[t] < e_init - 1e-9:
            zone = "offpeak"

        # --- Step 3: EV charging with PV priority, conditional grid ---
        if ev_active and ev_home_arr[t]:
            sess = session_of_step[t]
            if sess >= 0 and sess_remaining[sess] > 1e-9:
                rem_kwh = sess_remaining[sess]
                max_pwr = sess_pwr[sess]
                end_slot = sess_end[sess]

                # PV into EV first (free energy)
                ev_pv = min(pv_surplus, rem_kwh / dt, max_pwr)
                pv_to_ev[t] = ev_pv
                pv_surplus -= ev_pv
                rem_kwh -= ev_pv * dt

                # Force charge check: if we postpone grid charging, can we still finish?
                # Max energy achievable in future slots (excluding t) = (end - t) * max_pwr * dt
                future_capacity_kwh = (end_slot - t) * max_pwr * dt
                force_charge = rem_kwh > future_capacity_kwh - 1e-9

                if rem_kwh > 1e-9 and (zone == "offpeak" or force_charge):
                    max_grid_pwr = max_pwr - ev_pv
                    ev_grid = min(rem_kwh / dt, max(max_grid_pwr, 0.0))
                    grid_to_ev[t] = ev_grid
                    rem_kwh -= ev_grid * dt

                sess_remaining[sess] = max(rem_kwh, 0.0)

        # --- Step 4: Battery logic with remaining PV surplus ---
        ch_headroom_kw = max((Emax - E[t]) / (BATT_ETA_CH * dt), 0.0)
        dis_headroom_kw = max(E[t] * BATT_ETA_DIS / dt, 0.0)

        if zone == "peak":
            batt_to_load[t] = min(residual_load, P_dis_max, dis_headroom_kw)
            grid_to_load[t] = residual_load - batt_to_load[t]
            ch_from_pv = min(pv_surplus, P_ch_max, ch_headroom_kw)
            if batt_to_load[t] > 1e-9:
                ch_from_pv = 0.0   # avoid simultaneous charge and discharge
            pv_to_batt[t] = ch_from_pv
            pv_to_grid[t] = pv_surplus - ch_from_pv

        elif zone == "offpeak":
            ch_from_pv = min(pv_surplus, P_ch_max, ch_headroom_kw)
            pv_to_batt[t] = ch_from_pv
            rem_power = P_ch_max - ch_from_pv
            rem_head = ch_headroom_kw - ch_from_pv
            ch_from_grid = 0.0
            if GRID_CHARGING_ALLOWED and rem_power > 0 and rem_head > 0:
                ch_from_grid = min(rem_power, rem_head)
            grid_to_batt[t] = ch_from_grid
            pv_to_grid[t] = pv_surplus - ch_from_pv
            grid_to_load[t] = residual_load

        else:   # shoulder
            ch_from_pv = min(pv_surplus, P_ch_max, ch_headroom_kw)
            pv_to_batt[t] = ch_from_pv
            pv_to_grid[t] = pv_surplus - ch_from_pv
            grid_to_load[t] = residual_load

        # --- Step 5: SOC update ---
        p_ch_t = pv_to_batt[t] + grid_to_batt[t]
        p_dis_t = batt_to_load[t] + batt_to_ev[t]
        E[t + 1] = E[t] + BATT_ETA_CH * p_ch_t * dt \
                         - (1.0 / BATT_ETA_DIS) * p_dis_t * dt
        E[t + 1] = min(max(E[t + 1], 0.0), Emax)

    meta = {
        "tariff_low_gbp_per_kwh": tariff_low,
        "tariff_high_gbp_per_kwh": tariff_high,
        "terminal_window_hours": float(terminal_window_hours),
        "terminal_soc_kwh": float(E[-1]),
        "terminal_soc_constraint_met": bool(E[-1] + 1e-6 >= e_init),
        "ev_sessions_unmet": [float(r) for r in (sess_remaining if ev_active else [])],
    }
    return DispatchResult(
        name="Tariff aware heuristic",
        pv_to_load=pv_to_load, pv_to_batt=pv_to_batt, pv_to_grid=pv_to_grid,
        pv_to_ev=pv_to_ev,
        grid_to_load=grid_to_load, grid_to_batt=grid_to_batt,
        grid_to_ev=grid_to_ev,
        batt_to_load=batt_to_load, batt_to_ev=batt_to_ev,
        E=E, ev_home=ev_home_arr, meta=meta,
    )


def run_lp_optimal(data: CaseAData, ev_sched: Optional[EVSchedule]) -> DispatchResult:
    """Cost optimal LP via CVXPY with perfect foresight, EV constrained."""
    if not _HAS_CVXPY:
        raise ImportError("CVXPY is required. Install with: pip install cvxpy")

    T = data.n_steps
    dt = data.dt_hours
    pv = data.pv_kw
    load = data.load_kw
    tariff = data.import_tariff
    export = data.export_price

    # Decision variables
    pv_to_load = cp.Variable(T, nonneg=True)
    pv_to_batt = cp.Variable(T, nonneg=True)
    pv_to_grid = cp.Variable(T, nonneg=True)
    pv_to_ev   = cp.Variable(T, nonneg=True)
    grid_to_load = cp.Variable(T, nonneg=True)
    grid_to_batt = cp.Variable(T, nonneg=True)
    grid_to_ev   = cp.Variable(T, nonneg=True)
    batt_to_load = cp.Variable(T, nonneg=True)
    batt_to_ev   = cp.Variable(T, nonneg=True)
    E = cp.Variable(T + 1)

    p_ch = pv_to_batt + grid_to_batt
    p_dis = batt_to_load + batt_to_ev
    g_imp = grid_to_load + grid_to_batt + grid_to_ev
    g_exp = pv_to_grid

    e_init = BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC

    constraints = [
        pv_to_load + pv_to_batt + pv_to_grid + pv_to_ev <= pv,    # PV cap
        pv_to_load + grid_to_load + batt_to_load == load,         # load served
        p_ch <= BATT_P_CH_MAX_KW,
        p_dis <= BATT_P_DIS_MAX_KW,
        E >= 0,
        E <= BATT_CAPACITY_KWH,
        E[1:] == E[:-1]
                 + BATT_ETA_CH * p_ch * dt
                 - (1.0 / BATT_ETA_DIS) * p_dis * dt,
        E[0] == e_init,
    ]
    if ENFORCE_TERMINAL_SOC:
        constraints.append(E[T] >= e_init)
    if not GRID_CHARGING_ALLOWED:
        constraints.append(grid_to_batt == 0)

    # EV constraints
    ev_home_arr: np.ndarray
    if ev_sched is not None and EV_ENABLED:
        if not V2H_ALLOWED:
            constraints.append(batt_to_ev == 0)

        ev_home_arr = ev_sched.ev_home
        away_idx = np.where(~ev_home_arr)[0]
        if len(away_idx) > 0:
            constraints.append(pv_to_ev[away_idx] == 0)
            constraints.append(grid_to_ev[away_idx] == 0)
            constraints.append(batt_to_ev[away_idx] == 0)

        ev_charge_var = pv_to_ev + grid_to_ev + batt_to_ev
        for (start, end, req_kwh, max_pwr) in ev_sched.sessions:
            constraints.append(ev_charge_var[start:end + 1] <= max_pwr)
            constraints.append(cp.sum(ev_charge_var[start:end + 1]) * dt == req_kwh)
    else:
        ev_home_arr = np.zeros(T, dtype=bool)
        constraints += [pv_to_ev == 0, grid_to_ev == 0, batt_to_ev == 0]

    cost = dt * (tariff @ g_imp - export @ g_exp)
    prob = cp.Problem(cp.Minimize(cost), constraints)

    status = None
    used_solver = None
    for solver in LP_SOLVERS:
        try:
            kw = {"verbose": False}
            if solver == "SCS":
                kw.update(eps_abs=1e-9, eps_rel=1e-9, max_iters=100000)
            elif solver == "CLARABEL":
                kw.update(eps_abs=1e-9, eps_rel=1e-9)
            prob.solve(solver=solver, **kw)
            status = prob.status
            used_solver = solver
            if status in ("optimal", "optimal_inaccurate"):
                break
        except Exception as exc:
            print(f"[lp] Solver {solver} unavailable or failed: {exc}")

    if status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"LP did not converge (status={status})")

    def v(x):
        return np.asarray(x.value, dtype=float).ravel()

    meta = {
        "solver": used_solver,
        "status": status,
        "objective_gbp": float(prob.value),
        "terminal_soc_kwh": float(v(E)[-1]),
        "terminal_soc_constraint_met": True,
    }
    return DispatchResult(
        name="Cost optimal LP",
        pv_to_load=v(pv_to_load), pv_to_batt=v(pv_to_batt),
        pv_to_grid=v(pv_to_grid), pv_to_ev=v(pv_to_ev),
        grid_to_load=v(grid_to_load), grid_to_batt=v(grid_to_batt),
        grid_to_ev=v(grid_to_ev),
        batt_to_load=v(batt_to_load), batt_to_ev=v(batt_to_ev),
        E=v(E), ev_home=ev_home_arr, meta=meta,
    )


# =========================================================================
# Section 5: VERIFICATION
# =========================================================================

@dataclass
class CheckResult:
    name: str
    passed: bool
    residual: float
    detail: str = ""


def verify(result: DispatchResult, data: CaseAData,
           ev_sched: Optional[EVSchedule]) -> List[CheckResult]:
    tol = VERIFY_TOLERANCE
    T = data.n_steps
    dt = data.dt_hours
    checks: List[CheckResult] = []

    # 1. Power balance at the bus (PV_used + p_dis + g_imp == load + p_ch + g_exp + ev_charge)
    # Rearranged: PV must satisfy PV cap, load must be met, and the net of
    # all bus flows must sum to zero. Equivalently, PV total allocations +
    # discharge + import == load + charge + export + EV charge.
    lhs = result.pv_used + result.p_dis + result.g_imp
    rhs = data.load_kw + result.p_ch + result.g_exp + result.ev_charge
    # Note: batt_to_ev appears in both p_dis (lhs) and ev_charge (rhs) so it cancels;
    # similarly pv_to_ev and grid_to_ev appear once on each side by construction.
    bal = lhs - rhs
    res = float(np.max(np.abs(bal)))
    checks.append(CheckResult("Power balance at bus", res < tol, res))

    # 2. PV allocations <= PV available
    pv_over = float(np.max(result.pv_used - data.pv_kw))
    checks.append(CheckResult("PV allocations <= PV available",
                              pv_over < tol, max(pv_over, 0.0)))

    # 3. Load served exactly
    load_err = float(np.max(np.abs(
        result.pv_to_load + result.grid_to_load + result.batt_to_load - data.load_kw
    )))
    checks.append(CheckResult("Load served exactly", load_err < tol, load_err))

    # 4. SOC bounds
    soc_lo = float(np.min(result.E))
    soc_hi = float(np.max(result.E))
    ok = (soc_lo >= -tol) and (soc_hi <= BATT_CAPACITY_KWH + tol)
    checks.append(CheckResult(
        "SOC within [0, Emax]", ok,
        max(-soc_lo, soc_hi - BATT_CAPACITY_KWH),
        detail=f"min={soc_lo:.4f} kWh, max={soc_hi:.4f} kWh",
    ))

    # 5. SOC dynamics recomputed from first principles
    E_check = np.zeros(T + 1)
    E_check[0] = BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC
    for t in range(T):
        E_check[t + 1] = E_check[t] \
            + BATT_ETA_CH * result.p_ch[t] * dt \
            - (1.0 / BATT_ETA_DIS) * result.p_dis[t] * dt
    dyn_err = float(np.max(np.abs(E_check - result.E)))
    dyn_tol = 1e-4
    checks.append(CheckResult("SOC dynamics recurrence",
                              dyn_err < dyn_tol, dyn_err,
                              detail=f"tolerance = {dyn_tol}"))

    # 6. Power limits
    ch_over = float(np.max(result.p_ch - BATT_P_CH_MAX_KW))
    dis_over = float(np.max(result.p_dis - BATT_P_DIS_MAX_KW))
    over = max(ch_over, dis_over, 0.0)
    checks.append(CheckResult(
        "Charge / discharge within rating", over < tol, over,
        detail=f"max p_ch = {np.max(result.p_ch):.3f} kW, "
               f"max p_dis = {np.max(result.p_dis):.3f} kW",
    ))

    # 7. Non negative flows
    flows = [result.pv_to_load, result.pv_to_batt, result.pv_to_grid, result.pv_to_ev,
             result.grid_to_load, result.grid_to_batt, result.grid_to_ev,
             result.batt_to_load, result.batt_to_ev]
    worst_neg = float(min(np.min(f) for f in flows))
    checks.append(CheckResult("All flows non negative",
                              worst_neg >= -tol, max(-worst_neg, 0.0)))

    # 8. Grid charging compliance (only when banned)
    if not GRID_CHARGING_ALLOWED:
        violation = float(np.max(result.grid_to_batt))
        checks.append(CheckResult("Grid charging ban respected",
                                  violation < tol, violation))

    # 9. No simultaneous charge and discharge (soft)
    overlap = float(np.max(result.p_ch * result.p_dis))
    checks.append(CheckResult(
        "No simultaneous charge and discharge (soft)",
        overlap < 1e-3, overlap,
        detail="Can be nonzero legitimately if tariff < export price.",
    ))

    # 10. Terminal SOC
    if ENFORCE_TERMINAL_SOC:
        e_init = BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC
        diff = e_init - result.E[-1]
        checks.append(CheckResult(
            "Terminal SOC >= initial SOC", diff <= tol, max(diff, 0.0),
            detail=f"E_end = {result.E[-1]:.4f} kWh, E_init = {e_init:.4f} kWh",
        ))

    # --- EV checks ---
    if ev_sched is not None and EV_ENABLED:
        # 11. EV charges zero when away
        away_mask = ~ev_sched.ev_home
        ev_when_away = float(np.max(result.ev_charge[away_mask])) if np.any(away_mask) else 0.0
        checks.append(CheckResult(
            "EV charges only when home", ev_when_away < tol, ev_when_away,
            detail=f"EV charge during away slots max = {ev_when_away:.2e} kW",
        ))

        # 12. Power per session within per-session cap
        worst_over = 0.0
        for (s, e, _, pwr) in ev_sched.sessions:
            worst_over = max(worst_over, float(np.max(result.ev_charge[s:e + 1]) - pwr))
        checks.append(CheckResult(
            "EV charge power <= session rating",
            worst_over < tol, max(worst_over, 0.0),
        ))

        # 13. Session energy requirement met
        worst_gap = 0.0
        for (s, e, req, _) in ev_sched.sessions:
            delivered = float(np.sum(result.ev_charge[s:e + 1]) * dt)
            worst_gap = max(worst_gap, abs(delivered - req))
        ev_energy_tol = 1e-3   # slightly looser for solver precision
        checks.append(CheckResult(
            "EV session energy delivered == required",
            worst_gap < ev_energy_tol, worst_gap,
            detail=f"tolerance = {ev_energy_tol} kWh",
        ))

        # 14. V2H compliance
        if not V2H_ALLOWED:
            v2h_violation = float(np.max(result.batt_to_ev))
            checks.append(CheckResult(
                "V2H disabled: battery -> EV == 0",
                v2h_violation < tol, v2h_violation,
            ))

    # --- Cost checks ---
    cost_recomp = dt * float(np.sum(
        data.import_tariff * result.g_imp - data.export_price * result.g_exp
    ))
    meta_cost = result.meta.get("objective_gbp", None)
    if meta_cost is not None:
        diff = abs(cost_recomp - meta_cost)
        checks.append(CheckResult(
            "LP objective matches independent cost recomputation",
            diff < 1e-4, diff,
            detail=f"obj = {meta_cost:.4f} GBP, recomputed = {cost_recomp:.4f} GBP",
        ))
    checks.append(CheckResult(
        "Total cost is finite", bool(np.isfinite(cost_recomp)), 0.0,
        detail=f"cost = {cost_recomp:.4f} GBP",
    ))

    return checks


def print_checks(name: str, checks: List[CheckResult]) -> bool:
    print(f"\nVerification: {name}")
    print("-" * 76)
    all_ok = True
    for c in checks:
        tag = "PASS" if c.passed else "FAIL"
        line = f"  [{tag}] {c.name:<48s} residual = {c.residual:.2e}"
        if c.detail:
            line += f"\n         {c.detail}"
        print(line)
        all_ok = all_ok and c.passed
    print(f"  Summary: {sum(c.passed for c in checks)}/{len(checks)} checks passed")
    return all_ok


# =========================================================================
# Section 6: KPIs
# =========================================================================

@dataclass
class KPIs:
    pv_total: float
    load_total: float
    pv_to_load: float
    pv_to_batt: float
    pv_to_grid: float
    pv_to_ev: float
    grid_to_load: float
    grid_to_batt: float
    grid_to_ev: float
    batt_to_load: float
    batt_to_ev: float
    battery_throughput: float
    ev_total: float
    import_cost: float
    export_revenue: float
    net_cost: float
    self_consumption_ratio: float
    self_sufficiency_ratio: float
    soc_mean: float
    soc_min: float
    soc_max: float
    terminal_soc: float


def compute_kpis(result: DispatchResult, data: CaseAData) -> KPIs:
    dt = data.dt_hours
    pv_total = float(np.sum(data.pv_kw) * dt)
    load_total = float(np.sum(data.load_kw) * dt)

    pv_to_load = float(np.sum(result.pv_to_load) * dt)
    pv_to_batt = float(np.sum(result.pv_to_batt) * dt)
    pv_to_grid = float(np.sum(result.pv_to_grid) * dt)
    pv_to_ev   = float(np.sum(result.pv_to_ev) * dt)
    grid_to_load = float(np.sum(result.grid_to_load) * dt)
    grid_to_batt = float(np.sum(result.grid_to_batt) * dt)
    grid_to_ev   = float(np.sum(result.grid_to_ev) * dt)
    batt_to_load = float(np.sum(result.batt_to_load) * dt)
    batt_to_ev   = float(np.sum(result.batt_to_ev) * dt)
    throughput   = float(np.sum(result.p_ch) * dt)
    ev_total     = float(np.sum(result.ev_charge) * dt)

    import_cost = float(np.sum(data.import_tariff * result.g_imp) * dt)
    export_revenue = float(np.sum(data.export_price * result.g_exp) * dt)
    net_cost = import_cost - export_revenue

    pv_onsite = pv_to_load + pv_to_batt + pv_to_ev   # PV consumed on site incl. EV
    self_cons = pv_onsite / pv_total if pv_total > 1e-9 else float("nan")
    self_suff = (pv_to_load + batt_to_load) / load_total if load_total > 1e-9 else float("nan")

    return KPIs(
        pv_total=pv_total, load_total=load_total,
        pv_to_load=pv_to_load, pv_to_batt=pv_to_batt,
        pv_to_grid=pv_to_grid, pv_to_ev=pv_to_ev,
        grid_to_load=grid_to_load, grid_to_batt=grid_to_batt,
        grid_to_ev=grid_to_ev,
        batt_to_load=batt_to_load, batt_to_ev=batt_to_ev,
        battery_throughput=throughput, ev_total=ev_total,
        import_cost=import_cost, export_revenue=export_revenue, net_cost=net_cost,
        self_consumption_ratio=self_cons, self_sufficiency_ratio=self_suff,
        soc_mean=float(np.mean(result.E)),
        soc_min=float(np.min(result.E)),
        soc_max=float(np.max(result.E)),
        terminal_soc=float(result.E[-1]),
    )


def print_kpis(name: str, k: KPIs) -> None:
    print(f"\nKPI summary: {name}")
    print("-" * 76)
    print(f"  Energy (kWh):")
    print(f"    PV generated           : {k.pv_total:>9.2f}")
    print(f"    Load served            : {k.load_total:>9.2f}")
    print(f"    EV energy delivered    : {k.ev_total:>9.2f}")
    print(f"    PV -> Load             : {k.pv_to_load:>9.2f}")
    print(f"    PV -> Battery          : {k.pv_to_batt:>9.2f}")
    print(f"    PV -> Grid             : {k.pv_to_grid:>9.2f}")
    print(f"    PV -> EV               : {k.pv_to_ev:>9.2f}")
    print(f"    Grid -> Load           : {k.grid_to_load:>9.2f}")
    print(f"    Grid -> Battery        : {k.grid_to_batt:>9.2f}")
    print(f"    Grid -> EV             : {k.grid_to_ev:>9.2f}")
    print(f"    Battery -> Load        : {k.batt_to_load:>9.2f}")
    print(f"    Battery -> EV          : {k.batt_to_ev:>9.2f}")
    print(f"    Battery throughput     : {k.battery_throughput:>9.2f}")
    print(f"  Cost (GBP):")
    print(f"    Import cost            : {k.import_cost:>9.4f}")
    print(f"    Export revenue         : {k.export_revenue:>9.4f}")
    print(f"    Net cost               : {k.net_cost:>9.4f}")
    print(f"  Ratios:")
    print(f"    Self consumption ratio : {k.self_consumption_ratio:>9.3f}")
    print(f"    Self sufficiency ratio : {k.self_sufficiency_ratio:>9.3f}")
    print(f"  SOC (kWh):")
    print(f"    mean / min / max       : {k.soc_mean:.3f} / {k.soc_min:.3f} / {k.soc_max:.3f}")
    print(f"    Terminal SOC           : {k.terminal_soc:.3f}")


# =========================================================================
# Section 7: PLOTS
# =========================================================================

def _save(fig, path: Path) -> None:
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight")
    plt.close(fig)


def _legend_above_axes(ax, ncol: int, y: float = 1.02) -> None:
    """Place a legend horizontally above the axes, anchored above the top spine."""
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
    )


def plot_soc_comparison(results: Dict[str, DispatchResult],
                        data: CaseAData, out_path: Path) -> None:
    t_soc = pd.date_range(data.timestamp[0],
                          periods=data.n_steps + 1,
                          freq=f"{int(data.dt_hours * 60)}min")
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    colours = [COLORS["strat_heur"], COLORS["strat_lp"]]
    for i, (name, r) in enumerate(results.items()):
        ax.plot(t_soc, r.E, label=name, color=colours[i], lw=1.8)
    ax.axhline(BATT_CAPACITY_KWH, color=COLORS["bound"], ls=":", lw=1,
               label=f"E_max = {BATT_CAPACITY_KWH} kWh")
    ax.axhline(0, color=COLORS["bound"], ls=":", lw=1)
    ax.axhline(BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC,
               color=COLORS["axislight"], ls="--", lw=0.8,
               label="Initial SOC")
    ax.set_xlabel("Time")
    ax.set_ylabel("State of charge (kWh)")
    # Title pushed up to make room for the legend above the axes
    ax.set_title("Battery state of charge across the full horizon", pad=36)
    ax.set_ylim(-0.2, BATT_CAPACITY_KWH + 0.4)
    _legend_above_axes(ax, ncol=4, y=1.02)
    _save(fig, out_path)


def plot_dispatch_day(result: DispatchResult, data: CaseAData,
                      day_index: int, ev_sched: Optional[EVSchedule],
                      out_path: Path) -> None:
    """
    Three panel dispatch view for a single day:
      Panel 1: who serves the house load (stacked) plus PV, load, and EV charge
      Panel 2: grid flows with tariff overlay
      Panel 3: SOC with bounds and initial SOC reference
    """
    spd = int(round(24.0 / data.dt_hours))
    i0 = day_index * spd
    i1 = i0 + spd
    t = data.timestamp[i0:i1]

    fig, axes = plt.subplots(3, 1, figsize=FIGSIZE_PANEL, sharex=True)

    # Panel 1: load composition
    axes[0].stackplot(
        t,
        result.pv_to_load[i0:i1],
        result.batt_to_load[i0:i1],
        result.grid_to_load[i0:i1],
        labels=["PV -> Load", "Battery -> Load", "Grid -> Load"],
        colors=[COLORS["pv"], COLORS["batt_dis"], COLORS["import"]],
        alpha=0.85,
    )
    axes[0].plot(t, data.pv_kw[i0:i1], color=COLORS["pv"], lw=1.6, ls="--",
                 label="PV available")
    axes[0].plot(t, data.load_kw[i0:i1], color=COLORS["load"], lw=1.8,
                 label="House load")
    # EV charging power as a distinct solid line so it does not confuse with load
    ev_slice = result.ev_charge[i0:i1]
    if np.any(ev_slice > 1e-9):
        axes[0].plot(t, ev_slice, color=COLORS["ev"], lw=2.0,
                     label="EV charging power")
    axes[0].set_ylabel("Power (kW)")
    axes[0].set_title(f"Daily dispatch, {pd.Timestamp(t[0]).date()}  "
                      f"[{result.name}]")
    axes[0].legend(loc="upper left", ncol=2, fontsize=9)

    # EV away shading (if EV active)
    if ev_sched is not None and EV_ENABLED:
        home = ev_sched.ev_home[i0:i1]
        # Shade "away" regions on all three panels for context
        for ax in axes:
            # Find contiguous False runs
            in_away = False
            run_start = None
            for k in range(len(home)):
                if not home[k] and not in_away:
                    in_away = True
                    run_start = k
                elif home[k] and in_away:
                    ax.axvspan(t[run_start], t[k],
                               color=COLORS["ev_away"], alpha=0.5, zorder=0)
                    in_away = False
            if in_away:
                ax.axvspan(t[run_start], t[-1],
                           color=COLORS["ev_away"], alpha=0.5, zorder=0)

    # Panel 2: grid flows + tariff
    axes[1].fill_between(t, 0, result.g_imp[i0:i1],
                         color=COLORS["import"], alpha=0.55, label="Grid import")
    axes[1].fill_between(t, 0, -result.g_exp[i0:i1],
                         color=COLORS["export"], alpha=0.55, label="Grid export")
    axes[1].axhline(0, color=COLORS["zero"], lw=0.6)
    axes[1].set_ylabel("Grid power (kW)")
    axes[1].legend(loc="upper left")

    ax_t = axes[1].twinx()
    ax_t.plot(t, data.import_tariff[i0:i1],
              color=COLORS["tariff"], lw=1.4, ls="--")
    ax_t.set_ylabel("Import tariff (GBP / kWh)", color=COLORS["tariff"])
    ax_t.tick_params(axis="y", colors=COLORS["tariff"])
    ax_t.grid(False)
    ax_t.spines["top"].set_visible(False)

    # Panel 3: SOC
    t_soc = pd.date_range(t[0], periods=spd + 1, freq=f"{int(data.dt_hours*60)}min")
    axes[2].plot(t_soc, result.E[i0:i1 + 1], color=COLORS["soc"], lw=1.9)
    axes[2].fill_between(t_soc, 0, result.E[i0:i1 + 1],
                         color=COLORS["soc"], alpha=0.15)
    axes[2].axhline(BATT_CAPACITY_KWH, color=COLORS["bound"], ls=":", lw=1)
    axes[2].axhline(0, color=COLORS["bound"], ls=":", lw=1)
    axes[2].axhline(BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC,
                    color=COLORS["axislight"], ls="--", lw=0.8,
                    label="Initial SOC")
    axes[2].set_ylabel("SOC (kWh)")
    axes[2].set_xlabel("Time of day")
    axes[2].set_ylim(-0.2, BATT_CAPACITY_KWH + 0.4)
    axes[2].legend(loc="upper right")

    fig.align_ylabels(axes)
    fig.suptitle(f"{result.name}: single day dispatch (grey shading = EV away)")
    _save(fig, out_path)


def plot_cumulative_cost(results: Dict[str, DispatchResult],
                         data: CaseAData, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    colours = [COLORS["strat_heur"], COLORS["strat_lp"]]
    for i, (name, r) in enumerate(results.items()):
        step_cost = data.dt_hours * (data.import_tariff * r.g_imp
                                     - data.export_price * r.g_exp)
        cum = np.cumsum(step_cost)
        ax.plot(data.timestamp, cum, label=name, lw=1.9, color=colours[i])
    ax.axhline(0, color=COLORS["zero"], lw=0.6)
    ax.set_xlabel("Time")
    ax.set_ylabel("Cumulative net cost (GBP)")
    ax.set_title("Cumulative electricity cost across the horizon", pad=30)
    _legend_above_axes(ax, ncol=2, y=1.02)
    _save(fig, out_path)


def plot_energy_breakdown(kpis: Dict[str, KPIs], out_path: Path) -> None:
    all_categories = ["PV -> Load", "PV -> Batt", "PV -> Grid", "PV -> EV",
                      "Grid -> Load", "Grid -> Batt", "Grid -> EV",
                      "Batt -> Load"]
    all_getters = [
        lambda k: k.pv_to_load, lambda k: k.pv_to_batt,
        lambda k: k.pv_to_grid, lambda k: k.pv_to_ev,
        lambda k: k.grid_to_load, lambda k: k.grid_to_batt,
        lambda k: k.grid_to_ev, lambda k: k.batt_to_load,
    ]
    ev_indices = {3, 6}   # PV -> EV and Grid -> EV

    # Drop EV categories when EV is disabled so the chart has no zero bars
    if not EV_ENABLED:
        pairs = [(c, g) for i, (c, g) in enumerate(zip(all_categories, all_getters))
                 if i not in ev_indices]
        categories, getters = zip(*pairs)
    else:
        categories, getters = all_categories, all_getters

    names = list(kpis.keys())
    values = np.array([[g(k) for g in getters] for k in kpis.values()])
    colours = [COLORS["strat_heur"], COLORS["strat_lp"]]

    x = np.arange(len(categories))
    width = 0.38
    fig, ax = plt.subplots(figsize=FIGSIZE_BAR)
    for i, n in enumerate(names):
        bars = ax.bar(x + (i - 0.5) * width, values[i], width,
                      label=n, color=colours[i], edgecolor="white")
        for b, v in zip(bars, values[i]):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 2,
                    f"{v:.0f}", ha="center", va="bottom", fontsize=8.5,
                    color=colours[i])
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=18)
    ax.set_ylabel("Energy (kWh)")
    ax.set_xlabel("Flow category")
    ax.set_title("Energy breakdown by flow category (full horizon)", pad=30)
    _legend_above_axes(ax, ncol=2, y=1.02)
    _save(fig, out_path)


def plot_cost_breakdown(kpis: Dict[str, KPIs], out_path: Path) -> None:
    names = list(kpis.keys())
    imp = [k.import_cost for k in kpis.values()]
    exp = [-k.export_revenue for k in kpis.values()]
    net = [k.net_cost for k in kpis.values()]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    b1 = ax.bar(x - w, imp, w, color=COLORS["import"], label="Import cost")
    b2 = ax.bar(x,     exp, w, color=COLORS["export"], label="Export revenue (shown negative)")
    b3 = ax.bar(x + w, net, w, color=COLORS["neutral"], label="Net cost")
    for bars, vals in [(b1, imp), (b2, exp), (b3, net)]:
        for b, v in zip(bars, vals):
            y = b.get_height()
            offset = 0.6 if y >= 0 else -0.6
            ax.text(b.get_x() + b.get_width() / 2, y + offset,
                    f"{v:.2f}", ha="center",
                    va="bottom" if y >= 0 else "top", fontsize=8.5)
    ax.axhline(0, color=COLORS["zero"], lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Cost (GBP)")
    ax.set_xlabel("Strategy")
    ax.set_title("Cost breakdown by strategy (full horizon)", pad=30)
    _legend_above_axes(ax, ncol=3, y=1.02)
    _save(fig, out_path)


def plot_average_day(results: Dict[str, DispatchResult],
                     data: CaseAData, out_path: Path) -> None:
    spd = int(round(24.0 / data.dt_hours))
    n_days = data.n_steps // spd
    hours = np.arange(spd) * data.dt_hours

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.6), sharex=True)

    tariff_mean = data.import_tariff[: n_days * spd].reshape(n_days, spd).mean(axis=0)
    axes[0].plot(hours, tariff_mean, color=COLORS["tariff"], ls="--",
                 lw=1.6, label="Mean import tariff")
    axes[0].set_ylabel("Tariff (GBP / kWh)")

    ax2 = axes[0].twinx()
    ax2.grid(False)
    ax2.spines["top"].set_visible(False)
    colours = [COLORS["strat_heur"], COLORS["strat_lp"]]
    for i, (name, r) in enumerate(results.items()):
        net_grid = (r.g_imp - r.g_exp)[: n_days * spd].reshape(n_days, spd).mean(axis=0)
        ax2.plot(hours, net_grid, lw=1.7, color=colours[i],
                 label=f"{name}: net grid")
    ax2.set_ylabel("Net grid power (kW, + import / - export)")

    # Combined legend above top panel so neither gets stepped on by data
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2,
                   loc="lower center", bbox_to_anchor=(0.5, 1.04),
                   ncol=3, frameon=False)
    axes[0].set_title("Average daily profile: tariff and net grid flow", pad=34)

    for i, (name, r) in enumerate(results.items()):
        soc = r.E[: n_days * spd].reshape(n_days, spd).mean(axis=0)
        axes[1].plot(hours, soc, lw=1.7, color=colours[i], label=name)
    axes[1].axhline(BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC,
                    color=COLORS["axislight"], ls="--", lw=0.8,
                    label="Initial SOC")
    axes[1].set_ylabel("Mean SOC (kWh)")
    axes[1].set_xlabel("Hour of day")
    axes[1].set_xlim(0, 24)
    axes[1].xaxis.set_major_locator(mticker.MultipleLocator(3))
    axes[1].set_title("Average daily SOC profile")
    axes[1].legend(loc="upper right")

    fig.suptitle("Average 24 hour behaviour across the horizon", y=0.995)
    fig.subplots_adjust(hspace=0.45, top=0.90)
    _save(fig, out_path)


def plot_ev_profile(results: Dict[str, DispatchResult],
                    data: CaseAData, ev_sched: EVSchedule,
                    out_path: Path, days_to_show: int = EV_FIG_DAYS) -> None:
    """
    Dedicated EV figure.

    Panel 1: EV charge power over the first N days for both strategies, with
             dashed vertical lines at each session deadline (08:30 departures)
             and light grey shading for "EV away" windows.
    Panel 2: Cumulative EV energy delivered over the full horizon. A dashed
             step target shows cumulative requirement per session; both
             strategies must end every session on the target.
    """
    spd = int(round(24.0 / data.dt_hours))
    dt = data.dt_hours
    T = data.n_steps
    n_show = min(days_to_show * spd, T)
    t_show = data.timestamp[:n_show]

    fig, axes = plt.subplots(2, 1, figsize=FIGSIZE_EV)

    # Panel 1: EV charge power over first N days
    colours = [COLORS["strat_heur"], COLORS["strat_lp"]]
    for i, (name, r) in enumerate(results.items()):
        axes[0].plot(t_show, r.ev_charge[:n_show], lw=1.7,
                     color=colours[i], label=name)
    # Shade away windows
    home_show = ev_sched.ev_home[:n_show]
    in_away = False
    run_start = None
    for k in range(n_show):
        if not home_show[k] and not in_away:
            in_away = True
            run_start = k
        elif home_show[k] and in_away:
            axes[0].axvspan(t_show[run_start], t_show[k],
                            color=COLORS["ev_away"], alpha=0.55, zorder=0)
            in_away = False
    if in_away:
        axes[0].axvspan(t_show[run_start], t_show[-1],
                        color=COLORS["ev_away"], alpha=0.55, zorder=0)

    # Mark each session deadline (start of "away" after departure) up to days_to_show
    for (s, e, req, pwr) in ev_sched.sessions:
        if e < n_show:
            # Deadline is the instant AFTER end slot
            dl_t = data.timestamp[e] + pd.Timedelta(hours=dt)
            axes[0].axvline(dl_t, color=COLORS["ev_target"],
                            ls=":", lw=1.0, alpha=0.7)

    axes[0].set_ylabel("EV charge power (kW)")
    axes[0].set_xlabel(f"Time (first {days_to_show} days shown)")
    axes[0].set_title(f"EV charge power  |  grey = EV away, dotted = departure deadline",
                      pad=26)
    axes[0].set_xlim(t_show[0], t_show[-1])
    _legend_above_axes(axes[0], ncol=2, y=1.02)

    # Panel 2: cumulative EV energy over full horizon with target step
    for i, (name, r) in enumerate(results.items()):
        cum = np.cumsum(r.ev_charge) * dt
        axes[1].plot(data.timestamp, cum, lw=1.7,
                     color=colours[i], label=name)

    # Cumulative target: step up by required_kwh at each departure deadline
    cum_target = np.zeros(T)
    running = 0.0
    for (s, e, req, _) in ev_sched.sessions:
        running += req
        # Target becomes effective from slot e+1 onwards (after deadline)
        cum_target[min(e + 1, T - 1):] = running
    axes[1].plot(data.timestamp, cum_target, lw=1.5, ls="--",
                 color=COLORS["ev_target"], label="Required cumulative")

    axes[1].set_ylabel("Cumulative EV energy delivered (kWh)")
    axes[1].set_xlabel("Time")
    axes[1].set_title("Cumulative EV energy delivered vs required (full horizon)")
    axes[1].legend(loc="lower right")

    total_req = sum(s[2] for s in ev_sched.sessions)
    fig.suptitle(f"EV charging profile   |   total required energy = {total_req:.1f} kWh "
                 f"across {len(ev_sched.sessions)} sessions",
                 y=0.995)
    fig.subplots_adjust(hspace=0.55, top=0.90)
    _save(fig, out_path)


# =========================================================================
# Section 8: MAIN ORCHESTRATION
# =========================================================================

def timeseries_to_csv(result: DispatchResult, data: CaseAData, path: Path) -> None:
    df = pd.DataFrame({
        "timestamp": data.timestamp,
        "pv_kw": data.pv_kw,
        "load_kw": data.load_kw,
        "import_tariff_gbp_per_kwh": data.import_tariff,
        "export_price_gbp_per_kwh": data.export_price,
        "ev_home": result.ev_home.astype(int),
        "pv_to_load_kw": result.pv_to_load,
        "pv_to_batt_kw": result.pv_to_batt,
        "pv_to_grid_kw": result.pv_to_grid,
        "pv_to_ev_kw": result.pv_to_ev,
        "grid_to_load_kw": result.grid_to_load,
        "grid_to_batt_kw": result.grid_to_batt,
        "grid_to_ev_kw": result.grid_to_ev,
        "batt_to_load_kw": result.batt_to_load,
        "batt_to_ev_kw": result.batt_to_ev,
        "p_ch_kw": result.p_ch,
        "p_dis_kw": result.p_dis,
        "g_imp_kw": result.g_imp,
        "g_exp_kw": result.g_exp,
        "ev_charge_kw": result.ev_charge,
        "E_kwh": result.E[:-1],
    })
    df.to_csv(path, index=False)


def summary_table(kpis: Dict[str, KPIs]) -> pd.DataFrame:
    rows = [
        "PV generated (kWh)", "Load served (kWh)", "EV delivered (kWh)",
        "PV -> Load (kWh)", "PV -> Battery (kWh)", "PV -> Grid (kWh)", "PV -> EV (kWh)",
        "Grid -> Load (kWh)", "Grid -> Battery (kWh)", "Grid -> EV (kWh)",
        "Battery -> Load (kWh)", "Battery -> EV (kWh)",
        "Battery throughput (kWh)",
        "Import cost (GBP)", "Export revenue (GBP)", "Net cost (GBP)",
        "Self consumption ratio", "Self sufficiency ratio",
        "Terminal SOC (kWh)",
    ]
    data = {}
    for name, k in kpis.items():
        data[name] = [
            k.pv_total, k.load_total, k.ev_total,
            k.pv_to_load, k.pv_to_batt, k.pv_to_grid, k.pv_to_ev,
            k.grid_to_load, k.grid_to_batt, k.grid_to_ev,
            k.batt_to_load, k.batt_to_ev,
            k.battery_throughput,
            k.import_cost, k.export_revenue, k.net_cost,
            k.self_consumption_ratio, k.self_sufficiency_ratio,
            k.terminal_soc,
        ]
    df = pd.DataFrame(data, index=rows)
    if df.shape[1] == 2:
        df["Difference (B - A)"] = df.iloc[:, 1] - df.iloc[:, 0]
    return df


def main() -> None:
    apply_style()

    print("=" * 76)
    print("EGS Case A: Smart Home Energy Management (PV + Battery + Grid + EV)")
    print("=" * 76)
    print("Battery parameters:")
    print(f"  capacity             = {BATT_CAPACITY_KWH} kWh")
    print(f"  P_ch_max / P_dis_max = {BATT_P_CH_MAX_KW} / {BATT_P_DIS_MAX_KW} kW")
    print(f"  eta_ch / eta_dis     = {BATT_ETA_CH} / {BATT_ETA_DIS} "
          f"(round trip = {BATT_ETA_CH * BATT_ETA_DIS:.4f})")
    print(f"  initial SOC          = {BATT_CAPACITY_KWH * BATT_SOC_INIT_FRAC} kWh "
          f"({100 * BATT_SOC_INIT_FRAC:.0f}% of capacity)")
    print(f"  grid charging        = {'Allowed' if GRID_CHARGING_ALLOWED else 'Disallowed'}")
    print(f"Simulation: dt = {DT_HOURS} h, enforce terminal SOC = {ENFORCE_TERMINAL_SOC}")
    print(f"EV extension: enabled = {EV_ENABLED}, "
          f"schedule = variable (per-row from CSV), "
          f"V2H = {V2H_ALLOWED}")

    # 1. Load main data
    csv_path = find_file(CSV_CANDIDATES, "caseA_smart_home_30min_summer.csv")
    data = load_case_a(csv_path)

    # 2. Load EV events and build schedule
    ev_sched: Optional[EVSchedule] = None
    if EV_ENABLED:
        events_df = load_ev_events()
        ev_sched = build_ev_schedule(data, events_df)

    # 3. Run strategies
    print("\nRunning strategy A: tariff aware heuristic ...")
    res_heur = run_tariff_aware(data, ev_sched)
    print(f"  tariff bands: low <= {res_heur.meta['tariff_low_gbp_per_kwh']:.4f}, "
          f"high >= {res_heur.meta['tariff_high_gbp_per_kwh']:.4f} GBP/kWh")

    print("\nRunning strategy B: cost optimal LP ...")
    res_lp = run_lp_optimal(data, ev_sched)
    print(f"  solver = {res_lp.meta['solver']}, status = {res_lp.meta['status']}")
    print(f"  objective = {res_lp.meta['objective_gbp']:.4f} GBP")

    # 4. Verify
    checks_h = verify(res_heur, data, ev_sched)
    ok_h = print_checks(res_heur.name, checks_h)
    checks_l = verify(res_lp, data, ev_sched)
    ok_l = print_checks(res_lp.name, checks_l)

    # 5. KPIs
    k_h = compute_kpis(res_heur, data)
    k_l = compute_kpis(res_lp, data)
    print_kpis(res_heur.name, k_h)
    print_kpis(res_lp.name, k_l)

    # 6. Comparison table
    kpis = {res_heur.name: k_h, res_lp.name: k_l}
    table = summary_table(kpis)
    print("\n" + "=" * 76)
    print("Side by side comparison")
    print("=" * 76)
    with pd.option_context("display.float_format", "{:,.4f}".format,
                           "display.max_rows", None):
        print(table)
    if k_h.net_cost != 0:
        saving = k_h.net_cost - k_l.net_cost
        saving_pct = 100.0 * saving / abs(k_h.net_cost)
        print(f"\nLP saving over heuristic: {saving:.4f} GBP "
              f"({saving_pct:+.2f}% of heuristic net cost)")

    # 7. Plots
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"\nWriting outputs to: {OUTPUT_DIR}")
    results = {res_heur.name: res_heur, res_lp.name: res_lp}

    plot_soc_comparison(results, data, OUTPUT_DIR / "fig1_soc_comparison.png")
    for name, r in results.items():
        safe = name.lower().replace(" ", "_")
        plot_dispatch_day(r, data, SAMPLE_DAY, ev_sched,
                          OUTPUT_DIR / f"fig2_dispatch_day_{safe}.png")
    plot_cumulative_cost(results, data, OUTPUT_DIR / "fig3_cumulative_cost.png")
    plot_energy_breakdown(kpis, OUTPUT_DIR / "fig4_energy_breakdown.png")
    plot_cost_breakdown(kpis, OUTPUT_DIR / "fig5_cost_breakdown.png")
    plot_average_day(results, data, OUTPUT_DIR / "fig6_average_day.png")
    if ev_sched is not None and EV_ENABLED:
        plot_ev_profile(results, data, ev_sched,
                        OUTPUT_DIR / "fig7_ev_profile.png")

    # 8. CSV dumps
    for name, r in results.items():
        safe = name.lower().replace(" ", "_")
        timeseries_to_csv(r, data, OUTPUT_DIR / f"dispatch_{safe}.csv")
    table.to_csv(OUTPUT_DIR / "results_summary.csv")

    print("\n" + "=" * 76)
    if ok_h and ok_l:
        print("All verification checks passed.")
    else:
        print("WARNING: one or more checks failed. See the report above.")
    print(f"Outputs written to: {OUTPUT_DIR}")
    print("=" * 76)


if __name__ == "__main__":
    main()