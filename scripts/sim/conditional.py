#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar


ROOT = Path(__file__).resolve().parents[2]

CONFIRM = (
    ROOT
    / "results"
    / "simulation"
    / "confirmatory"
    / "replicates"
)

OUT = (
    ROOT
    / "results"
    / "conditional_ipcw"
)

REPLICATE = OUT / "replicate_r001"

SOLVER = ROOT / "build" / "survtree"

RUN_EXPERIMENTS = (
    ROOT / "scripts" / "core/train.py"
)

TARGET_REP = (
    CONFIRM
    / "S1_n1000_c50_strong_confirmatory_r001"
)


BETA_TRUE = 0.75

TARGET_CENSORING = 0.50

LAMBDA_GRID = [
    0.0,
    0.5,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
]

MIN_LEAF = 20

MIN_WEIGHT_LEAF = 0.0

DEPTH = 2

TIMEOUT = 3600.0

NEW_CENSOR_SEED = 9750001

MIN_G = 1e-6

ARMS = [
    "marginal_km",
    "conditional_estimated",
    "conditional_oracle",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            obj,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )


def require(path: Path) -> Path:
    if not path.exists():
        raise RuntimeError(f"Required path missing: {path}")
    return path


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print()
    print("$ " + " ".join(command))

    start = time.time()

    completed = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )

    elapsed = time.time() - start

    log_path.write_text(completed.stdout)

    print(completed.stdout)

    print(
        f"command return={completed.returncode} "
        f"wall={elapsed:.3f}s"
    )

    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed; see {log_path}"
        )



def load_external_calibration_pool() -> pd.DataFrame:

    pieces = []

    paths = sorted(
        CONFIRM.glob(
            "S1_n1000_c20_strong_confirmatory_r*/"
            "dataset/observed.csv"
        )
    )

    paths = paths[:40]
    if len(paths) != 40:
        raise RuntimeError(
            "External calibration pool is unexpectedly small: "
            f"{len(paths)} complete replicates"
        )

    for observed_path in paths:

        rep = observed_path.parent.parent

        oracle_path = rep / "dataset" / "oracle.csv"

        observed = pd.read_csv(observed_path)
        oracle = pd.read_csv(oracle_path)

        if len(observed) != 1000 or len(oracle) != 1000:
            raise RuntimeError(
                f"Unexpected calibration size: {rep}"
            )

        if not observed["pid"].equals(oracle["pid"]):
            raise RuntimeError(
                f"PID mismatch in calibration replicate: {rep}"
            )

        pieces.append(
            pd.DataFrame(
                {
                    "x0": observed["x0"].to_numpy(float),
                    "event_time":
                        oracle["event_time"].to_numpy(float),
                }
            )
        )

    result = pd.concat(
        pieces,
        ignore_index=True,
    )

    expected_n = 1000 * len(paths)

    if len(result) != expected_n:
        raise RuntimeError(
            f"Expected calibration N={expected_n}; got {len(result)}"
        )

    return result


def calibrate_lambda0(reference: pd.DataFrame) -> float:

    x0 = reference["x0"].to_numpy(float)

    t = reference["event_time"].to_numpy(float)

    z = 2.0 * x0 - 1.0

    multiplier = np.exp(BETA_TRUE * z)

    def expected_censoring(lambda0: float) -> float:

        rate = lambda0 * multiplier

        return float(
            np.mean(
                1.0 - np.exp(-rate * t)
            )
        )

    def root(lambda0: float) -> float:
        return (
            expected_censoring(lambda0)
            - TARGET_CENSORING
        )

    lambda0 = float(
        brentq(
            root,
            1e-8,
            10.0,
            xtol=1e-14,
            rtol=1e-14,
        )
    )

    achieved = expected_censoring(lambda0)

    if abs(achieved - TARGET_CENSORING) > 1e-10:
        raise RuntimeError(
            "External calibration failed: "
            f"{achieved}"
        )

    print()
    print("EXTERNAL CENSORING CALIBRATION")
    print(f"reference_n       = {len(reference)}")
    print(f"beta_true         = {BETA_TRUE:.17g}")
    print(f"lambda0_true      = {lambda0:.17g}")
    print(f"reference_target  = {TARGET_CENSORING:.17g}")
    print(f"reference_achieved= {achieved:.17g}")

    return lambda0



def make_new_observed(
    lambda0_true: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    old_observed = pd.read_csv(
        TARGET_REP / "dataset" / "observed.csv"
    )

    oracle = pd.read_csv(
        TARGET_REP / "dataset" / "oracle.csv"
    )

    if not old_observed["pid"].equals(oracle["pid"]):
        raise RuntimeError(
            "Target observed/oracle PID mismatch"
        )

    x0 = old_observed["x0"].to_numpy(float)

    event_time = oracle[
        "event_time"
    ].to_numpy(float)

    z = 2.0 * x0 - 1.0

    censor_rate = (
        lambda0_true
        * np.exp(BETA_TRUE * z)
    )

    rng = np.random.default_rng(
        NEW_CENSOR_SEED
    )

    censor_time = rng.exponential(
        scale=1.0 / censor_rate
    )

    event = (
        event_time <= censor_time
    ).astype(int)

    observed_time = np.minimum(
        event_time,
        censor_time,
    )

    new_observed = old_observed[
        [
            "pid",
            "x0",
            "x1",
            "x2",
            "x3",
            "x4",
            "x5",
        ]
    ].copy()

    new_observed["time"] = observed_time
    new_observed["event"] = event

    new_oracle = oracle.copy()

    new_oracle[
        "conditional_censor_time"
    ] = censor_time

    new_oracle[
        "conditional_censor_rate"
    ] = censor_rate

    new_oracle[
        "conditional_censor_multiplier"
    ] = np.exp(BETA_TRUE * z)

    rate = float(
        np.mean(event == 0)
    )

    lo = x0 < 0.5
    hi = ~lo

    print()
    print("NEW CONDITIONAL CENSORING SAMPLE")
    print(f"seed                = {NEW_CENSOR_SEED}")
    print(f"realized censoring  = {rate:.6f}")
    print(
        "censoring x0<0.5    = "
        f"{np.mean(event[lo] == 0):.6f}"
    )
    print(
        "censoring x0>=0.5   = "
        f"{np.mean(event[hi] == 0):.6f}"
    )
    print(
        "hazard multiplier range = "
        f"[{np.min(np.exp(BETA_TRUE*z)):.6f}, "
        f"{np.max(np.exp(BETA_TRUE*z)):.6f}]"
    )

    return new_observed, new_oracle



class MarginalKM:

    def __init__(
        self,
        times: np.ndarray,
        survival: np.ndarray,
    ):
        self.times = times
        self.survival = survival

    @classmethod
    def fit(
        cls,
        observed_time: np.ndarray,
        event: np.ndarray,
    ) -> "MarginalKM":

        unique = np.unique(observed_time)

        surv = 1.0

        values = []

        for t in unique:

            at_risk = int(
                np.sum(observed_time >= t)
            )

            cens = int(
                np.sum(
                    (observed_time == t)
                    & (event == 0)
                )
            )

            surv *= (
                1.0
                - cens / at_risk
            )

            values.append(surv)

        return cls(
            unique.astype(float),
            np.asarray(values, dtype=float),
        )

    def g_ge(self, t: float) -> float:
        idx = int(
            np.searchsorted(
                self.times,
                t,
                side="left",
            )
            - 1
        )

        if idx < 0:
            return 1.0

        return float(self.survival[idx])

    def g_gt(self, t: float) -> float:
        idx = int(
            np.searchsorted(
                self.times,
                t,
                side="right",
            )
            - 1
        )

        if idx < 0:
            return 1.0

        return float(self.survival[idx])


def fit_exponential_ph(
    frame: pd.DataFrame,
) -> dict:

    y = frame["time"].to_numpy(float)

    event = frame["event"].to_numpy(int)

    z = (
        2.0 * frame["x0"].to_numpy(float)
        - 1.0
    )

    dc = 1 - event

    d = int(dc.sum())

    if d <= 0:
        raise RuntimeError(
            "No censoring events available for "
            "conditional censoring model."
        )

    sum_dc_z = float(
        np.dot(dc, z)
    )

    def profile_negative_loglik(
        beta: float,
    ) -> float:

        eta = np.clip(
            beta * z,
            -50.0,
            50.0,
        )

        weighted_exposure = float(
            np.sum(
                y * np.exp(eta)
            )
        )

        if (
            not math.isfinite(weighted_exposure)
            or weighted_exposure <= 0.0
        ):
            return float("inf")

        lambda0 = d / weighted_exposure

        ll = (
            d * math.log(lambda0)
            + beta * sum_dc_z
            - lambda0 * weighted_exposure
        )

        return -ll

    result = minimize_scalar(
        profile_negative_loglik,
        method="bounded",
        bounds=(-5.0, 5.0),
        options={
            "xatol": 1e-12,
            "maxiter": 1000,
        },
    )

    if not result.success:
        raise RuntimeError(
            "Conditional censoring MLE failed: "
            f"{result.message}"
        )

    beta = float(result.x)

    exposure = float(
        np.sum(
            y * np.exp(beta * z)
        )
    )

    lambda0 = d / exposure

    return {
        "beta": beta,
        "lambda0": float(lambda0),
        "num_censoring_events": d,
        "n": int(len(frame)),
    }



def conditional_g(
    time_value: float,
    x0: float,
    lambda0: float,
    beta: float,
) -> float:

    z = 2.0 * float(x0) - 1.0

    rate = (
        lambda0
        * math.exp(beta * z)
    )

    return math.exp(
        -rate * float(time_value)
    )


def make_ipcw(
    train_for_g: pd.DataFrame,
    target: pd.DataFrame,
    grid: np.ndarray,
    arm: str,
    lambda0_true: float,
) -> tuple[np.ndarray, np.ndarray, dict]:

    t_train = train_for_g[
        "time"
    ].to_numpy(float)

    d_train = train_for_g[
        "event"
    ].to_numpy(int)

    if arm == "marginal_km":

        km = MarginalKM.fit(
            t_train,
            d_train,
        )

        nuisance = {
            "mode": arm,
            "n_fit": int(len(train_for_g)),
        }

        def g_survivor(tau, x0):
            return km.g_gt(float(tau))

        def g_event(t, x0):
            return km.g_ge(float(t))

    elif arm == "conditional_estimated":

        fit = fit_exponential_ph(
            train_for_g
        )

        nuisance = {
            "mode": arm,
            **fit,
        }

        def g_survivor(tau, x0):
            return conditional_g(
                tau,
                x0,
                fit["lambda0"],
                fit["beta"],
            )

        def g_event(t, x0):
            return conditional_g(
                t,
                x0,
                fit["lambda0"],
                fit["beta"],
            )

    elif arm == "conditional_oracle":

        nuisance = {
            "mode": arm,
            "n_fit": int(len(train_for_g)),
            "beta": BETA_TRUE,
            "lambda0": lambda0_true,
        }

        def g_survivor(tau, x0):
            return conditional_g(
                tau,
                x0,
                lambda0_true,
                BETA_TRUE,
            )

        def g_event(t, x0):
            return conditional_g(
                t,
                x0,
                lambda0_true,
                BETA_TRUE,
            )

    else:
        raise ValueError(arm)

    n = len(target)
    k = len(grid)

    zmat = np.zeros(
        (n, k),
        dtype=float,
    )

    wmat = np.zeros(
        (n, k),
        dtype=float,
    )

    times = target[
        "time"
    ].to_numpy(float)

    events = target[
        "event"
    ].to_numpy(int)

    x0s = target[
        "x0"
    ].to_numpy(float)

    minimum_seen = 1.0

    for i in range(n):

        t = float(times[i])
        d = int(events[i])
        x0 = float(x0s[i])

        for j, tau in enumerate(grid):

            tau = float(tau)

            zmat[i, j] = (
                1.0
                if t > tau
                else 0.0
            )

            if t > tau:

                g = float(
                    g_survivor(
                        tau,
                        x0,
                    )
                )

            elif d == 1 and t <= tau:

                g = float(
                    g_event(
                        t,
                        x0,
                    )
                )

            else:

                wmat[i, j] = 0.0
                continue

            minimum_seen = min(
                minimum_seen,
                g,
            )

            if (
                not math.isfinite(g)
                or g < MIN_G
            ):
                raise RuntimeError(
                    f"{arm}: G={g} below "
                    f"minimum at row={i}, "
                    f"tau={tau}"
                )

            wmat[i, j] = 1.0 / g

    nuisance[
        "minimum_G_used"
    ] = minimum_seen

    return zmat, wmat, nuisance



FEATURES = [
    "x0",
    "x1",
    "x2",
    "x3",
    "x4",
    "x5",
]


def create_prepared(
    out_dir: Path,
    train: pd.DataFrame,
    test: pd.DataFrame,
    grid: np.ndarray,
    alpha: np.ndarray,
    arm: str,
    lambda0_true: float,
) -> dict:

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    z_train, w_train, nuisance = make_ipcw(
        train,
        train,
        grid,
        arm,
        lambda0_true,
    )

    z_test, w_test, _ = make_ipcw(
        train,
        test,
        grid,
        arm,
        lambda0_true,
    )

    def solver_frame(
        frame,
        z,
        w,
    ):

        result = frame[
            FEATURES
        ].reset_index(drop=True).copy()

        for k in range(len(grid)):
            result[f"z{k}"] = z[:, k]

        for k in range(len(grid)):
            result[f"w{k}"] = w[:, k]

        return result

    train_solver = solver_frame(
        train,
        z_train,
        w_train,
    )

    test_solver = solver_frame(
        test,
        z_test,
        w_test,
    )

    train_solver.to_csv(
        out_dir / "train_multihorizon.csv",
        index=False,
    )

    test_solver.to_csv(
        out_dir / "test_multihorizon.csv",
        index=False,
    )

    train_ref = pd.DataFrame(
        {
            "source_index":
                train["_source_index"].to_numpy(int),
            "observed_time":
                train["time"].to_numpy(float),
            "event":
                train["event"].to_numpy(int),
            "id":
                train["pid"].to_numpy(),
        }
    )

    test_ref = pd.DataFrame(
        {
            "source_index":
                test["_source_index"].to_numpy(int),
            "observed_time":
                test["time"].to_numpy(float),
            "event":
                test["event"].to_numpy(int),
            "id":
                test["pid"].to_numpy(),
        }
    )

    train_ref.to_csv(
        out_dir / "train_reference.csv",
        index=False,
    )

    test_ref.to_csv(
        out_dir / "test_reference.csv",
        index=False,
    )

    metadata = {
        "format_version":
            "conditional-ipcw-sensitivity-v1",
        "event_column": "event",
        "time_column": "time",
        "id_column": "pid",
        "feature_columns_original": FEATURES,
        "feature_columns_solver": FEATURES,
        "feature_medians": {},
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "seed": int(NEW_CENSOR_SEED),
        "source_input":
            "conditional_ipcw_sensitivity",
        "test_input":
            "conditional_ipcw_sensitivity",
        "time_grid":
            [float(v) for v in grid],
        "time_weights":
            [float(v) for v in alpha],
        "time_weighting": "explicit-frozen",
        "train_fraction": 1.0,
        "ipcw": nuisance,
        "files": {
            "train":
                "train_multihorizon.csv",
            "test":
                "test_multihorizon.csv",
            "train_reference":
                "train_reference.csv",
            "test_reference":
                "test_reference.csv",
        },
    }

    write_json(
        out_dir / "metadata.json",
        metadata,
    )

    mass = float(
        np.dot(
            alpha,
            w_train.sum(axis=0),
        )
    )

    return {
        "nuisance": nuisance,
        "integrated_ipcw_mass": mass,
    }



def prepared_mass(
    prepared: Path,
) -> float:

    meta = read_json(
        prepared / "metadata.json"
    )

    alpha = np.asarray(
        meta["time_weights"],
        dtype=float,
    )

    frame = pd.read_csv(
        prepared / "train_multihorizon.csv"
    )

    w = np.column_stack(
        [
            frame[f"w{k}"].to_numpy(float)
            for k in range(len(alpha))
        ]
    )

    return float(
        np.dot(
            alpha,
            w.sum(axis=0),
        )
    )


def verify_frozen_mass_formula() -> None:

    experiment = read_json(
        TARGET_REP
        / "validation"
        / "experiment.json"
    )

    selection = (
        TARGET_REP
        / "validation"
        / "selection_prepared"
    )

    final = (
        TARGET_REP
        / "validation"
        / "final_prepared"
    )

    selection_mass = prepared_mass(selection)
    final_mass = prepared_mass(final)

    ratio = final_mass / selection_mass

    frozen = float(
        experiment["lambda_scale"]
    )

    diff = abs(ratio - frozen)

    tol = 1e-12 * (
        1.0
        + abs(ratio)
        + abs(frozen)
    )

    print()
    print("FROZEN IPCW-MASS FORMULA CHECK")
    print(
        f"selection_mass = {selection_mass:.17g}"
    )
    print(
        f"final_mass     = {final_mass:.17g}"
    )
    print(
        f"computed scale = {ratio:.17g}"
    )
    print(
        f"frozen scale   = {frozen:.17g}"
    )
    print(
        f"abs diff       = {diff:.3e}"
    )

    if diff > tol:
        raise RuntimeError(
            "Our IPCW-mass formula does not "
            "reproduce the frozen protocol."
        )

    print("FROZEN IPCW-MASS FORMULA: PASS")



def choose_lambda(
    summary: pd.DataFrame,
) -> pd.Series:

    frame = summary.copy()

    frame = frame[
        frame["method"]
        == "shared-monotone"
    ].copy()

    if len(frame) != len(LAMBDA_GRID):
        raise RuntimeError(
            "Unexpected number of lambda rows: "
            f"{len(frame)}"
        )

    frame["test_ibs"] = pd.to_numeric(
        frame["test_ibs"],
        errors="raise",
    )

    best = float(
        frame["test_ibs"].min()
    )

    tolerance = (
        1e-12
        * (1.0 + abs(best))
    )

    eligible = frame[
        frame["test_ibs"]
        <= best + tolerance
    ].copy()

    eligible["_splits"] = pd.to_numeric(
        eligible["num_splits"],
        errors="coerce",
    ).fillna(np.inf)

    eligible["_lambda"] = pd.to_numeric(
        eligible["lambda"],
        errors="raise",
    )

    eligible["_runtime"] = pd.to_numeric(
        eligible["runtime_ms"],
        errors="coerce",
    ).fillna(np.inf)

    eligible.sort_values(
        [
            "_splits",
            "_lambda",
            "_runtime",
        ],
        inplace=True,
    )

    return eligible.iloc[0]


def fit_arm(
    arm: str,
    full: pd.DataFrame,
    train_idx: list[int],
    val_idx: list[int],
    test_idx: list[int],
    grid: np.ndarray,
    alpha: np.ndarray,
    lambda0_true: float,
) -> dict:

    print()
    print("=" * 90)
    print(f"ARM: {arm}")
    print("=" * 90)

    arm_root = REPLICATE / arm

    if arm_root.exists():
        shutil.rmtree(arm_root)

    train = (
        full.iloc[train_idx]
        .copy()
        .reset_index(drop=False)
        .rename(columns={"index": "_source_index"})
    )

    validation = (
        full.iloc[val_idx]
        .copy()
        .reset_index(drop=False)
        .rename(columns={"index": "_source_index"})
    )

    test = (
        full.iloc[test_idx]
        .copy()
        .reset_index(drop=False)
        .rename(columns={"index": "_source_index"})
    )

    train_validation = (
        full.iloc[train_idx + val_idx]
        .copy()
        .reset_index(drop=False)
        .rename(columns={"index": "_source_index"})
    )

    selection_prepared = (
        arm_root / "selection_prepared"
    )

    final_prepared = (
        arm_root / "final_prepared"
    )

    selection_info = create_prepared(
        selection_prepared,
        train,
        validation,
        grid,
        alpha,
        arm,
        lambda0_true,
    )

    final_info = create_prepared(
        final_prepared,
        train_validation,
        test,
        grid,
        alpha,
        arm,
        lambda0_true,
    )

    selection_runs = (
        arm_root / "selection_runs"
    )

    selection_cmd = [
        sys.executable,
        str(RUN_EXPERIMENTS),
        "--prepared-dir",
        str(selection_prepared),
        "--solver",
        str(SOLVER),
        "--output-dir",
        str(selection_runs),
        "--depth",
        str(DEPTH),
        "--lambda-values",
        ",".join(
            f"{v:.17g}"
            for v in LAMBDA_GRID
        ),
        "--methods",
        "shared-monotone",
        "--min-samples-leaf",
        str(MIN_LEAF),
        "--min-weight-leaf",
        f"{MIN_WEIGHT_LEAF:.17g}",
        "--timeout-seconds",
        f"{TIMEOUT:.17g}",
        "--backend",
        "cuda",
    ]

    run(
        selection_cmd,
        arm_root / "run_selection.log",
    )

    summary = pd.read_csv(
        selection_runs / "summary.csv"
    )

    chosen = choose_lambda(summary)

    selected_lambda = float(
        chosen["lambda"]
    )

    selection_mass = float(
        selection_info[
            "integrated_ipcw_mass"
        ]
    )

    final_mass = float(
        final_info[
            "integrated_ipcw_mass"
        ]
    )

    lambda_scale = (
        final_mass
        / selection_mass
    )

    final_lambda = (
        selected_lambda
        * lambda_scale
    )

    print()
    print(
        f"selected_lambda = "
        f"{selected_lambda:.17g}"
    )
    print(
        f"selection IBS   = "
        f"{float(chosen['test_ibs']):.17g}"
    )
    print(
        f"selection splits= "
        f"{int(chosen['num_splits'])}"
    )
    print(
        f"selection mass  = "
        f"{selection_mass:.17g}"
    )
    print(
        f"final mass      = "
        f"{final_mass:.17g}"
    )
    print(
        f"lambda scale    = "
        f"{lambda_scale:.17g}"
    )
    print(
        f"final lambda    = "
        f"{final_lambda:.17g}"
    )

    final_runs = (
        arm_root / "final_runs"
    )

    final_cmd = [
        sys.executable,
        str(RUN_EXPERIMENTS),
        "--prepared-dir",
        str(final_prepared),
        "--solver",
        str(SOLVER),
        "--output-dir",
        str(final_runs),
        "--depth",
        str(DEPTH),
        "--lambda-values",
        f"{final_lambda:.17g}",
        "--methods",
        "shared-monotone",
        "--min-samples-leaf",
        str(MIN_LEAF),
        "--min-weight-leaf",
        f"{MIN_WEIGHT_LEAF:.17g}",
        "--timeout-seconds",
        f"{TIMEOUT:.17g}",
        "--backend",
        "cuda",
    ]

    run(
        final_cmd,
        arm_root / "run_final.log",
    )

    final_summary = pd.read_csv(
        final_runs / "summary.csv"
    )

    if len(final_summary) != 1:
        raise RuntimeError(
            f"{arm}: final summary should have 1 row"
        )

    final_row = final_summary.iloc[0]

    certified = bool(
        final_row[
            "global_optimality_certified"
        ]
    )

    if not certified:
        raise RuntimeError(
            f"{arm}: final tree not globally certified"
        )

    predictions = list(
        final_runs.glob(
            "lambda_*/shared-monotone/"
            "test_predictions.csv"
        )
    )

    if len(predictions) != 1:
        raise RuntimeError(
            f"{arm}: expected one final prediction "
            f"file, found {len(predictions)}"
        )

    pred = pd.read_csv(predictions[0])

    test_reference = pd.read_csv(
        final_prepared / "test_reference.csv"
    )

    if len(pred) != len(test_reference):
        raise RuntimeError(
            f"{arm}: prediction/reference length mismatch"
        )

    return {
        "arm": arm,
        "selected_lambda": selected_lambda,
        "selection_validation_ibs":
            float(chosen["test_ibs"]),
        "selection_num_splits":
            int(chosen["num_splits"]),
        "selection_mass":
            selection_mass,
        "final_mass":
            final_mass,
        "lambda_scale":
            lambda_scale,
        "final_lambda":
            final_lambda,
        "test_ibs":
            float(final_row["test_ibs"]),
        "num_splits":
            int(final_row["num_splits"]),
        "global_optimality_certified":
            certified,
        "prediction_path":
            str(predictions[0]),
        "test_reference_path":
            str(
                final_prepared
                / "test_reference.csv"
            ),
        "selection_nuisance":
            selection_info["nuisance"],
        "final_nuisance":
            final_info["nuisance"],
    }



def oracle_ise(
    result: dict,
    oracle: pd.DataFrame,
    alpha: np.ndarray,
) -> float:

    pred = pd.read_csv(
        result["prediction_path"]
    )

    ref = pd.read_csv(
        result["test_reference_path"]
    )

    truth = (
        oracle.set_index("pid")
        .loc[
            ref["id"].to_numpy(),
            [
                f"true_s{k}"
                for k in range(8)
            ],
        ]
        .to_numpy(float)
    )

    prediction = np.column_stack(
        [
            pred[f"pred_s{k}"].to_numpy(float)
            for k in range(8)
        ]
    )

    subject_loss = (
        np.square(
            prediction - truth
        )
        * alpha.reshape(1, -1)
    ).sum(axis=1) / alpha.sum()

    return float(
        subject_loss.mean()
    )



def main() -> None:

    print("=" * 90)
    print("CONDITIONAL IPCW SENSITIVITY — REPLICATE r001")
    print("=" * 90)

    for path in [
        SOLVER,
        RUN_EXPERIMENTS,
        TARGET_REP / "dataset" / "observed.csv",
        TARGET_REP / "dataset" / "oracle.csv",
        TARGET_REP / "validation" / "experiment.json",
        TARGET_REP / "validation" / "splits" / "split_manifest.json",
    ]:
        require(path)

    print()
    print("solver sha256:")
    print(sha256(SOLVER))

    print()
    print("run_multihorizon_experiments sha256:")
    print(sha256(RUN_EXPERIMENTS))

    verify_frozen_mass_formula()

    reference = load_external_calibration_pool()

    lambda0_true = calibrate_lambda0(reference)

    new_observed, new_oracle = make_new_observed(
        lambda0_true
    )

    if REPLICATE.exists():
        shutil.rmtree(REPLICATE)

    REPLICATE.mkdir(
        parents=True,
        exist_ok=True,
    )

    new_observed.to_csv(
        REPLICATE / "new_observed.csv",
        index=False,
    )

    new_oracle.to_csv(
        REPLICATE / "new_oracle.csv",
        index=False,
    )

    experiment = read_json(
        TARGET_REP
        / "validation"
        / "experiment.json"
    )

    grid = np.asarray(
        experiment[
            "time_grid_fixed_from_training_split"
        ],
        dtype=float,
    )

    alpha = np.asarray(
        experiment[
            "time_weights_fixed_from_training_split"
        ],
        dtype=float,
    )

    if len(grid) != 8 or len(alpha) != 8:
        raise RuntimeError(
            "Expected exactly eight frozen horizons"
        )

    split = read_json(
        TARGET_REP
        / "validation"
        / "splits"
        / "split_manifest.json"
    )

    train_idx = [
        int(x)
        for x in split[
            "source_row_indices"
        ]["train"]
    ]

    val_idx = [
        int(x)
        for x in split[
            "source_row_indices"
        ]["validation"]
    ]

    test_idx = [
        int(x)
        for x in split[
            "source_row_indices"
        ]["test"]
    ]

    expected_train = int(split["n_train"])
    expected_validation = int(split["n_validation"])
    expected_test = int(split["n_test"])

    observed_sizes = (
        len(train_idx),
        len(val_idx),
        len(test_idx),
    )

    expected_sizes = (
        expected_train,
        expected_validation,
        expected_test,
    )

    if observed_sizes != expected_sizes:
        raise RuntimeError(
            "Frozen split size mismatch versus manifest: "
            f"observed={observed_sizes}, "
            f"expected={expected_sizes}"
        )

    all_indices = train_idx + val_idx + test_idx

    if (
        len(all_indices) != len(new_observed)
        or len(set(all_indices)) != len(new_observed)
        or min(all_indices) < 0
        or max(all_indices) >= len(new_observed)
    ):
        raise RuntimeError(
            "Frozen split indices do not form an exact "
            "partition of the target dataset."
        )

    print()
    print("FROZEN SPLIT CONTRACT")
    print(
        f"train/validation/test = "
        f"{expected_train}/"
        f"{expected_validation}/"
        f"{expected_test}"
    )
    print(
        f"train+validation      = "
        f"{expected_train + expected_validation}"
    )
    print("frozen split identity = PASS")

    results = []

    for arm in ARMS:

        result = fit_arm(
            arm,
            new_observed,
            train_idx,
            val_idx,
            test_idx,
            grid,
            alpha,
            lambda0_true,
        )

        result["oracle_ise"] = oracle_ise(
            result,
            new_oracle,
            alpha,
        )

        results.append(result)

    for stage in [
        "selection_prepared",
        "final_prepared",
    ]:

        base = pd.read_csv(
            REPLICATE
            / ARMS[0]
            / stage
            / "train_multihorizon.csv"
        )

        for arm in ARMS[1:]:

            other = pd.read_csv(
                REPLICATE
                / arm
                / stage
                / "train_multihorizon.csv"
            )

            for col in (
                FEATURES
                + [f"z{k}" for k in range(8)]
            ):

                if not np.array_equal(
                    base[col].to_numpy(),
                    other[col].to_numpy(),
                ):
                    raise RuntimeError(
                        f"Cross-arm identity failed: "
                        f"{stage} {col}"
                    )

    rows = []

    for r in results:

        sel = r["selection_nuisance"]
        fin = r["final_nuisance"]

        rows.append(
            {
                "arm": r["arm"],
                "selected_lambda":
                    r["selected_lambda"],
                "final_lambda":
                    r["final_lambda"],
                "validation_ibs":
                    r["selection_validation_ibs"],
                "test_ibs":
                    r["test_ibs"],
                "oracle_ise":
                    r["oracle_ise"],
                "num_splits":
                    r["num_splits"],
                "optimality_certified":
                    r[
                        "global_optimality_certified"
                    ],
                "beta_hat_selection":
                    sel.get("beta"),
                "beta_hat_final":
                    fin.get("beta"),
                "lambda0_hat_selection":
                    sel.get("lambda0"),
                "lambda0_hat_final":
                    fin.get("lambda0"),
            }
        )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        REPLICATE / "replicate_summary.csv",
        index=False,
    )

    manifest = {
        "status": "REPLICATE_PASS",
        "purpose":
            "conditional censoring sensitivity",
        "scenario": "S1",
        "sample_size": 1000,
        "signal": "strong",
        "target_censoring": TARGET_CENSORING,
        "beta_true": BETA_TRUE,
        "lambda0_true": lambda0_true,
        "external_calibration_cell":
            "S1_n1000_c20_strong",
        "external_calibration_replicates":
            int(len(reference) // 1000),
        "external_calibration_n":
            int(len(reference)),
        "new_censor_seed":
            NEW_CENSOR_SEED,
        "same_X_T_C_and_split_across_arms":
            True,
        "frozen_grid":
            grid.tolist(),
        "frozen_time_weights":
            alpha.tolist(),
        "lambda_grid":
            LAMBDA_GRID,
        "depth": DEPTH,
        "min_samples_leaf":
            MIN_LEAF,
        "solver_sha256":
            sha256(SOLVER),
        "runner_sha256":
            sha256(RUN_EXPERIMENTS),
        "results":
            rows,
    }

    write_json(
        REPLICATE / "REPLICATE_MANIFEST.json",
        manifest,
    )

    print()
    print("=" * 90)
    print("REPLICATE RESULTS")
    print("=" * 90)
    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "Cross-arm X/Z/split identity: PASS"
    )

    print(
        "All final global optimality certificates: PASS"
    )

    print()
    print(
        "IMPORTANT: this is one replicate replicate. "
        "No scientific ordering is required yet."
    )

    print(
        "The 50-replicate experiment is run only "
        "after this implementation replicate passes."
    )

    print()
    print(
        "replicate_summary="
        f"{REPLICATE / 'replicate_summary.csv'}"
    )

    print(
        "manifest="
        f"{REPLICATE / 'REPLICATE_MANIFEST.json'}"
    )

    print()
    print(
        "STATUS: CONDITIONAL IPCW REPLICATE PASS"
    )


if __name__ == "__main__":
    main()
