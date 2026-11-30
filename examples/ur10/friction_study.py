"""UR10 dynamics identification with smooth friction, scored against a known truth.

Fits the friction-truth fixture (``friction_truth.py``) with FIGAROH's physically
constrained fit (``select_stage: physical_fit``, pseudo-inertia LMI per link,
friction and reflected inertia >= 0) for each candidate model:

- ``nominal``: the nominal URDF, no drivetrain (what a controller has before ID)
- ``rigid_only``: inertias fitted, no friction or rotor inertia
- ``sign``: + Coulomb sign(v) + viscous + rotor inertia (FIGAROH's historical model)
- ``smooth``: + tanh(v/eps) Coulomb + viscous + rotor inertia, eps tuned
- ``stribeck``: + smooth Stribeck amplitude, eps and v_s tuned

Widths are chosen on the ``tuning`` split; every score is on the held-out
``validation`` split. For each fitted model the identified URDF (inertials only)
and a drivetrain sidecar YAML are exported, reloaded and checked against the
in-memory prediction (runtime parity). Outputs go to ``--out`` (default
``results/friction_study``): ``metrics.json``, ``validation_metrics.csv``,
``urdf_delta.csv``/``.md``, ``friction_params.csv``, plots and per-model exports.

    python friction_study.py                # from examples/ur10
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
import yaml

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
project_root = HERE.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from examples import identification_reference as ref  # noqa: E402
from examples.ur10 import friction_truth as ft  # noqa: E402
from examples.ur10 import identification_truth as rigid  # noqa: E402
from figaroh.tools.friction import (  # noqa: E402
    drivetrain_sidecar,
    friction_model_from_config,
    friction_settings,
    friction_torque,
)
from figaroh.tools.regressor import build_regressor_basic  # noqa: E402

CONFIG = HERE / "config" / "ur10_friction_study.yaml"
JOINTS = rigid.JOINTS
SHORT = ["pan", "lift", "elbow", "wrist1", "wrist2", "wrist3"]
LOW_SPEED = 0.05  # rad/s, |dq_true| below this is "low speed"
# Velocity noise is 2e-3 rad/s; widths below 2.5x that are not considered.
EPS_GRID = [0.005, 0.01, 0.02, 0.05, 0.1]
VS_GRID = [0.03, 0.05, 0.08, 0.12, 0.2]

# Fixed colour per model (reference categorical palette, never re-ordered)
COLORS = {
    "nominal": "#8f8e89",
    "rigid_only": "#eda100",
    "sign": "#eb6834",
    "smooth": "#1baf7a",
    "stribeck": "#2a78d6",
    "truth": "#0b0b0b",
}
LABELS = {
    "nominal": "Nominal URDF",
    "rigid_only": "Rigid only",
    "sign": "Sign Coulomb",
    "smooth": "Smooth Coulomb (tanh)",
    "stribeck": "Smooth Stribeck",
    "truth": "Truth",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# --- identification ---------------------------------------------------------


MASS_BOUNDS = (
    "config"  # "config" (the YAML's) or None (unbounded), set by --no-mass-bounds
)


def make_identification(friction_spec, has_friction=True, has_ia=True):
    from figaroh.tools.robot import load_robot

    from examples.ur10.utils.ur10_tools import UR10Identification

    class FrictionFixture(UR10Identification):
        def load_trajectory_data(self, data_source=None):
            split = Path(data_source).stem if data_source else "train"
            d = ft.load_split(split)
            return {
                "timestamps": d["t"].reshape(-1, 1),
                "positions": d["q"],
                "velocities": d["dq"],
                "accelerations": d["ddq"],
                "torques": d["tau"],
            }

        def process_kinematics_data(self, filter_config=None):
            self.processed_data = {
                k: self.raw_data[k]
                for k in ("timestamps", "positions", "velocities", "accelerations")
            }

    robot = load_robot(
        str(rigid.URDF), package_dirs=str(HERE.parents[1] / "models"), load_by_urdf=True
    )
    ident = FrictionFixture(robot, str(CONFIG))
    ps = ident.identif_config
    ps["ts"] = 1.0 / rigid.SAMPLE_RATE_HZ
    ps["has_friction"] = has_friction
    ps["has_actuator_inertia"] = has_ia
    ps["friction_model"] = friction_model_from_config(friction_spec, len(JOINTS))
    if MASS_BOUNDS is None:
        ps["physical_fit"]["mass_ratio_bounds"] = None
    ps["act_Jid"] = [ident.model.getJointId(j) for j in JOINTS]
    ps["act_J"] = [ident.model.joints[j] for j in ps["act_Jid"]]
    ps["act_idxq"] = [J.idx_q for J in ps["act_J"]]
    ps["act_idxv"] = [J.idx_v for J in ps["act_J"]]
    ident.initialize()
    return ident


def fit(name, friction_spec=None, has_friction=True, has_ia=True):
    t0 = time.perf_counter()
    ident = make_identification(friction_spec, has_friction, has_ia)
    ident.solve(decimate=False, plotting=False)
    sel = ident.selected
    if not sel.accepted or sel.stage != "physical_fit":
        raise RuntimeError(f"{name}: physical fit not accepted ({sel.reason})")
    names = list(ident.standard_parameter.keys())
    if list(sel.names) != names:
        raise RuntimeError(
            f"{name}: selected names are not the standard parameter order"
        )
    return {
        "name": name,
        "ident": ident,
        "theta": dict(zip(names, map(float, sel.values))),
        "friction": friction_settings(ident.identif_config),
        "has_friction": has_friction,
        "has_ia": has_ia,
        "runtime_s": time.perf_counter() - t0,
        "solver": f"{sel.effective_method}: {sel.reason}",
    }


def predict(result, d) -> np.ndarray:
    """In-memory prediction: full regressor x selected standard vector."""
    ident = result["ident"]
    W = build_regressor_basic(
        ident.robot, d["q"], d["dq"], d["ddq"], ident.identif_config
    )
    theta = np.array(list(result["theta"].values()))
    return (W @ theta).reshape(len(JOINTS), -1).T


def score(pred, d) -> dict:
    err_meas = pred - d["tau"]
    err_true = pred - d["tau_true"]
    scale = np.sqrt(np.mean(d["tau_true"] ** 2, axis=0))
    low = np.abs(d["dq_true"]) < LOW_SPEED
    rmse_true = np.sqrt(np.mean(err_true**2, axis=0))
    return {
        "rmse_meas": np.sqrt(np.mean(err_meas**2, axis=0)),
        "rmse_true": rmse_true,
        "nrmse_true_pct": 100 * rmse_true / scale,
        "bias": err_true.mean(0),
        "peak": np.abs(err_true).max(0),
        "low_speed_rmse": np.array(
            [np.sqrt(np.mean(err_true[low[:, j], j] ** 2)) for j in range(len(JOINTS))]
        ),
        "effort_rms": scale,
    }


def tune(kind, tuning) -> tuple:
    """Grid search of the fixed widths on the tuning split (overall nRMSE)."""
    rows, best = [], None
    grid = (
        [(e, None) for e in EPS_GRID]
        if kind == "smooth"
        else list(itertools.product(EPS_GRID, VS_GRID))
    )
    for eps, vs in grid:
        spec = {"type": "smooth_coulomb_viscous", "epsilon": eps}
        if kind == "stribeck":
            spec = {"type": "smooth_stribeck", "epsilon": eps, "v_s": vs}
        try:
            res = fit(kind, spec)
        except RuntimeError as exc:  # rejected fit: recorded, never selected
            rows.append(
                {
                    "epsilon": eps,
                    "v_s": vs,
                    "tuning_nrmse_pct": None,
                    "rejected": str(exc),
                }
            )
            print(f"  tune {kind}: eps={eps} v_s={vs} -> rejected ({exc})")
            continue
        s = score(predict(res, tuning), tuning)
        nrmse = float(np.mean(100 * s["rmse_meas"] / s["effort_rms"]))
        rows.append({"epsilon": eps, "v_s": vs, "tuning_nrmse_pct": nrmse})
        print(f"  tune {kind}: eps={eps} v_s={vs} -> tuning nRMSE {nrmse:.3f} %")
        if best is None or nrmse < best[0]:
            best = (nrmse, spec, res)
    return best[1], best[2], rows


# --- export and runtime parity ----------------------------------------------


def export(result, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ident = result["ident"]
    lumped = ref.lumped_nominal_urdf(rigid.URDF, out_dir / "nominal_lumped.urdf")
    urdf = Path(
        ident.export_urdf(str(lumped), output_path=str(out_dir / "identified.urdf"))
    )
    side = drivetrain_sidecar(
        result["theta"],
        JOINTS,
        result["friction"],
        robot_urdf="identified.urdf",
        gear_ratios=ident.identif_config.get("reduction_ratio") or None,
    )
    (out_dir / "drivetrain.yaml").write_text(yaml.safe_dump(side, sort_keys=False))
    pd.Series(result["theta"]).to_csv(out_dir / "parameters.csv", header=["value"])
    ref_model = ref.reference_model(lumped, ident.selected.link_p10(JOINTS))
    model = pin.buildModelFromUrdf(str(urdf))
    return {
        "urdf": urdf,
        "sidecar": out_dir / "drivetrain.yaml",
        "urdf_parity_nm": ref.effort_parity(model, ref_model),
    }


def runtime_effort(urdf: Path, sidecar: Path, d) -> np.ndarray:
    """Independent runtime model: Pinocchio RNEA of the exported URDF plus the
    sidecar's reflected inertia and friction, nothing from the fit in memory."""
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    side = yaml.safe_load(sidecar.read_text())
    tau = np.array([pin.rnea(model, data, *x) for x in zip(d["q"], d["dq"], d["ddq"])])
    for j, joint in enumerate(side["joint_names"]):
        p = side["joint_parameters"][joint]
        f = p["friction"]
        tau[:, j] += (p["reflected_inertia_kg_m2"] or 0.0) * d["ddq"][:, j]
        if f["coulomb_nm"] is None:
            continue
        tau[:, j] += friction_torque(
            d["dq"][:, j],
            f["viscous_nm_s_per_rad"],
            f["coulomb_nm"],
            f.get("stribeck_delta_nm"),
            f["model"],
            f.get("epsilon_rad_s"),
            f.get("v_s_rad_s"),
        )
    return tau


# --- URDF delta (link inertials) --------------------------------------------


def rms(e) -> dict:
    """Per-joint RMS of an (n, 6) array."""
    return dict(zip(JOINTS, np.sqrt(np.mean(e**2, 0)).round(4).tolist()))


def link_inertials(model: pin.Model) -> dict:
    out = {}
    for joint in JOINTS:
        body = model.inertias[model.getJointId(joint)]
        out[joint] = {
            "mass": float(body.mass),
            "com": np.array(body.lever),
            "Ic": np.array(body.inertia),
        }
    return out


def inertial_delta(a: dict, b: dict) -> dict:
    """Change from ``a`` to ``b`` per link: mass, COM, rotational inertia at COM."""
    rows = {}
    for joint in JOINTS:
        x, y = a[joint], b[joint]
        rows[joint] = {
            "dmass_kg": y["mass"] - x["mass"],
            "dmass_pct": 100 * (y["mass"] - x["mass"]) / x["mass"],
            "dcom_mm": 1000 * float(np.linalg.norm(y["com"] - x["com"])),
            "dcom_xyz_mm": (1000 * (y["com"] - x["com"])).round(2).tolist(),
            "dIc_pct": 100
            * float(np.linalg.norm(y["Ic"] - x["Ic"]) / np.linalg.norm(x["Ic"])),
        }
    return rows


# --- plots ------------------------------------------------------------------


def _style(ax, title=None):
    ax.set_facecolor("#fcfcfb")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")


def plot_rmse(scores: dict, path: Path):
    models = [
        m
        for m in ("nominal", "rigid_only", "sign", "smooth", "stribeck")
        if m in scores
    ]
    fig, ax = plt.subplots(figsize=(9, 3.6), facecolor="#fcfcfb")
    width = 0.8 / len(models)
    x = np.arange(len(JOINTS))
    for k, m in enumerate(models):
        ax.bar(
            x + (k - (len(models) - 1) / 2) * width,
            scores[m]["nrmse_true_pct"],
            width * 0.88,
            color=COLORS[m],
            label=LABELS[m],
        )
    ax.set_yscale("log")
    ax.set_xticks(x, SHORT)
    ax.set_ylabel("held-out nRMSE vs true effort [%] (log)", fontsize=8, color=MUTED)
    _style(ax, "Held-out torque error per joint (validation split, never fitted)")
    ax.legend(
        fontsize=8,
        frameon=False,
        ncol=len(models),
        loc="upper left",
        bbox_to_anchor=(0, -0.12),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_timeseries(val, preds: dict, path: Path, seconds=(0.0, 8.0)):
    rows = (val["t"] >= seconds[0]) & (val["t"] <= seconds[1])
    fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, facecolor="#fcfcfb")
    for j, ax in enumerate(axes.ravel()):
        ax.plot(
            val["t"][rows],
            val["tau"][rows, j],
            color=GRID,
            linewidth=3,
            label="Measured (noisy)",
        )
        for m in ("sign", "stribeck"):
            ax.plot(
                val["t"][rows],
                preds[m][rows, j],
                color=COLORS[m],
                linewidth=1.2,
                label=LABELS[m],
            )
        _style(ax, f"{SHORT[j]} [N·m]")
    axes[-1, 0].set_xlabel("time [s]", fontsize=8, color=MUTED)
    axes[-1, 1].set_xlabel("time [s]", fontsize=8, color=MUTED)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=3, loc="lower center")
    fig.suptitle(
        "Held-out effort: measurement and predictions", fontsize=10, x=0.01, ha="left"
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_friction_curves(results: dict, path: Path):
    v = np.linspace(-0.6, 0.6, 1201)
    d = ft.TRUTH_DRIVETRAIN
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), facecolor="#fcfcfb")
    for j, ax in enumerate(axes.ravel()):
        joint = JOINTS[j]
        truth = friction_torque(
            v,
            d["viscous_nm_s_per_rad"][j],
            d["coulomb_nm"][j],
            d["stribeck_delta_nm"][j],
            "smooth_stribeck",
            d["epsilon_rad_s"],
            d["v_s_rad_s"],
        )
        ax.plot(
            v,
            truth,
            color=COLORS["truth"],
            linewidth=3.5,
            alpha=0.25,
            label=LABELS["truth"],
        )
        for m in ("sign", "smooth", "stribeck"):
            r = results[m]
            th, s = r["theta"], r["friction"]
            eps = None if s["epsilon"] is None else s["epsilon"][j]
            vs = None if s["v_s"] is None else s["v_s"][j]
            curve = friction_torque(
                v,
                th[f"fv_{joint}"],
                th[f"fs_{joint}"],
                th.get(f"fst_{joint}"),
                s["type"],
                eps,
                vs,
            )
            ax.plot(v, curve, color=COLORS[m], linewidth=1.3, label=LABELS[m])
        _style(ax, f"{SHORT[j]}: friction [N·m] vs velocity [rad/s]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=4, loc="lower center")
    fig.suptitle(
        "Identified friction curves against the truth", fontsize=10, x=0.01, ha="left"
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_residual_vs_velocity(val, preds: dict, path: Path):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), facecolor="#fcfcfb")
    for j, ax in enumerate(axes.ravel()):
        for m in ("sign", "stribeck"):
            ax.scatter(
                val["dq_true"][:, j],
                preds[m][:, j] - val["tau_true"][:, j],
                s=6,
                color=COLORS[m],
                alpha=0.5,
                linewidths=0,
                label=LABELS[m],
            )
        ax.axvspan(-LOW_SPEED, LOW_SPEED, color=GRID, alpha=0.5, linewidth=0)
        _style(ax, f"{SHORT[j]}: error [N·m] vs velocity [rad/s]")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=8,
        frameon=False,
        ncol=2,
        loc="lower center",
        markerscale=2,
    )
    fig.suptitle(
        "Held-out prediction error against velocity (band: |v| < 0.05 rad/s)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_tuning(rows: list, path: Path):
    df = (
        pd.DataFrame(rows)
        .pivot(index="epsilon", columns="v_s", values="tuning_nrmse_pct")
        .astype(float)
    )
    fig, ax = plt.subplots(figsize=(5.4, 3.8), facecolor="#fcfcfb")
    cmap = plt.get_cmap("Blues_r").copy()
    cmap.set_bad(GRID)  # rejected fits: neutral, not the colour of a bad score
    im = ax.imshow(np.ma.masked_invalid(df.to_numpy()), cmap=cmap, aspect="auto")
    ax.set_xticks(range(df.shape[1]), [f"{v:g}" for v in df.columns])
    ax.set_yticks(range(df.shape[0]), [f"{v:g}" for v in df.index])
    ax.set_xlabel("v_s [rad/s]", fontsize=8, color=MUTED)
    ax.set_ylabel("epsilon [rad/s]", fontsize=8, color=MUTED)
    for (i, k), value in np.ndenumerate(df.to_numpy()):
        if not np.isfinite(value):
            ax.text(k, i, "rejected", ha="center", va="center", fontsize=6, color=MUTED)
            continue
        ax.text(
            k,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            fontsize=7,
            color="#ffffff" if value < np.nanmedian(df.to_numpy()) else INK,
        )
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_title("Smooth Stribeck: tuning-split nRMSE [%]", fontsize=9, loc="left")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_urdf_delta(delta_nominal: dict, delta_truth: dict, path: Path):
    metrics = [
        ("dmass_pct", "mass change [%]"),
        ("dcom_mm", "COM shift [mm]"),
        ("dIc_pct", "inertia-at-COM change [%]"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), facecolor="#fcfcfb")
    x = np.arange(len(JOINTS))
    for ax, (key, title) in zip(axes, metrics):
        a = [abs(delta_nominal[j][key]) for j in JOINTS]
        b = [abs(delta_truth[j][key]) for j in JOINTS]
        ax.bar(
            x - 0.2,
            a,
            0.36,
            color=COLORS["stribeck"],
            label="identified vs nominal (what changed)",
        )
        ax.bar(
            x + 0.2,
            b,
            0.36,
            color=COLORS["sign"],
            label="identified vs truth (remaining error)",
        )
        ax.set_xticks(x, SHORT, fontsize=8)
        _style(ax, "|" + title + "|")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=2, loc="lower center")
    fig.suptitle(
        "Link inertials of the exported URDF (smooth Stribeck model)",
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --- main -------------------------------------------------------------------

DOCS = HERE.parents[1] / "docs" / "development" / "ur10-friction-study"
PUBLISHED = [
    "metrics.json",
    "validation_metrics.csv",
    "friction_params.csv",
    "urdf_delta.csv",
    "urdf_delta.md",
    "models/stribeck/identified.urdf",
    "models/stribeck/drivetrain.yaml",
    "models/stribeck/parameters.csv",
    "plots/heldout_nrmse_per_joint.png",
    "plots/heldout_effort_timeseries.png",
    "plots/friction_curves.png",
    "plots/residual_vs_velocity.png",
    "plots/stribeck_tuning_grid.png",
    "plots/urdf_delta.png",
]


def publish(out: Path, docs: Path = DOCS) -> None:
    """Copy the committed subset of a run next to the study note."""
    import shutil

    for rel in PUBLISHED:
        (docs / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / rel, docs / rel)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", default=None, help="default results/friction_study[_unbounded]"
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help=f"copy the report subset to {DOCS.relative_to(HERE.parents[1])}",
    )
    parser.add_argument(
        "--no-mass-bounds",
        action="store_true",
        help="drop physical_fit.mass_ratio_bounds (comparison run)",
    )
    args = parser.parse_args(argv)
    global MASS_BOUNDS
    if args.no_mass_bounds:
        MASS_BOUNDS = None
    args.out = args.out or str(
        HERE
        / "results"
        / ("friction_study_unbounded" if args.no_mass_bounds else "friction_study")
    )
    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)

    train, tuning, val = (ft.load_split(s) for s in ("train", "tuning", "validation"))

    results = {
        "rigid_only": fit("rigid_only", None, has_friction=False, has_ia=False),
        "sign": fit("sign", {"type": "coulomb_viscous"}),
    }
    print("tuning smooth Coulomb width")
    smooth_spec, results["smooth"], smooth_rows = tune("smooth", tuning)
    print("tuning smooth Stribeck widths")
    stribeck_spec, results["stribeck"], stribeck_rows = tune("stribeck", tuning)

    nominal = pin.buildModelFromUrdf(str(rigid.URDF))
    data = nominal.createData()
    preds = {
        "nominal": np.array(
            [pin.rnea(nominal, data, *x) for x in zip(val["q"], val["dq"], val["ddq"])]
        )
    }
    for name, r in results.items():
        preds[name] = predict(r, val)
    scores = {m: score(p, val) for m, p in preds.items()}
    train_scores = {m: score(predict(r, train), train) for m, r in results.items()}

    # truth-model decomposition on the held-out split
    truth_model = rigid.truth_model()
    parts = ft.truth_effort(truth_model, val["q"], val["dq"], val["ddq"])

    exports, parity, decomposition = {}, {}, {}
    for name in ("rigid_only", "sign", "smooth", "stribeck"):
        r = results[name]
        exports[name] = export(r, out / "models" / name)
        rt = runtime_effort(exports[name]["urdf"], exports[name]["sidecar"], val)
        parity[name] = {
            "urdf_vs_fit_rnea_max_nm": exports[name]["urdf_parity_nm"],
            "runtime_vs_in_memory_max_nm": float(np.abs(rt - preds[name]).max()),
        }
        # Which part of the model carries the remaining error. Rotor inertia
        # is lumped with the links (pan/lift Ia are collinear with the link
        # inertia about the joint axis), friction is the velocity-only part.
        m = pin.buildModelFromUrdf(str(exports[name]["urdf"]))
        dm = m.createData()
        rb = np.array(
            [pin.rnea(m, dm, *x) for x in zip(val["q"], val["dq"], val["ddq"])]
        )
        th = r["theta"]
        ia = np.array([th.get(f"Ia_{j}", 0.0) for j in JOINTS]) * val["ddq"]
        fr = preds[name] - rb - ia
        decomposition[name] = {
            "inertial_rmse_nm (links + rotor vs truth)": rms(
                rb + ia - parts["rigid"] - parts["inertia"]
            ),
            "friction_rmse_nm (vs truth friction)": rms(fr - parts["friction"]),
        }

    # parameter recovery (drivetrain)
    d = ft.TRUTH_DRIVETRAIN
    param_rows = []
    for j, joint in enumerate(JOINTS):
        row = {
            "joint": joint,
            "Fc_truth": d["coulomb_nm"][j],
            "dFs_truth": d["stribeck_delta_nm"][j],
            "Fv_truth": d["viscous_nm_s_per_rad"][j],
            "Ia_truth": d["reflected_inertia_kg_m2"][j],
        }
        for name in ("sign", "smooth", "stribeck"):
            th = results[name]["theta"]
            row[f"Fc_{name}"] = th[f"fs_{joint}"]
            row[f"Fv_{name}"] = th[f"fv_{joint}"]
            row[f"Ia_{name}"] = th[f"Ia_{joint}"]
            if name == "stribeck":
                row["dFs_stribeck"] = th[f"fst_{joint}"]
        param_rows.append(row)
    params_df = pd.DataFrame(param_rows)
    params_df.to_csv(out / "friction_params.csv", index=False, float_format="%.5g")

    # URDF delta of the selected model's exported inertials
    best = "stribeck"
    ident_model = pin.buildModelFromUrdf(str(exports[best]["urdf"]))
    nom_l, id_l, tr_l = (
        link_inertials(nominal),
        link_inertials(ident_model),
        link_inertials(truth_model),
    )
    delta_nominal, delta_truth, nominal_vs_truth = (
        inertial_delta(nom_l, id_l),
        inertial_delta(tr_l, id_l),
        inertial_delta(tr_l, nom_l),
    )
    delta_rows = []
    for joint in JOINTS:
        delta_rows.append(
            {
                "link_of": joint,
                "mass_nominal": nom_l[joint]["mass"],
                "mass_identified": id_l[joint]["mass"],
                "mass_truth": tr_l[joint]["mass"],
                "dmass_vs_nominal_pct": delta_nominal[joint]["dmass_pct"],
                "dcom_vs_nominal_mm": delta_nominal[joint]["dcom_mm"],
                "dcom_xyz_vs_nominal_mm": delta_nominal[joint]["dcom_xyz_mm"],
                "dIc_vs_nominal_pct": delta_nominal[joint]["dIc_pct"],
                "mass_err_vs_truth_pct": delta_truth[joint]["dmass_pct"],
                "com_err_vs_truth_mm": delta_truth[joint]["dcom_mm"],
                "Ic_err_vs_truth_pct": delta_truth[joint]["dIc_pct"],
                "nominal_mass_err_vs_truth_pct": nominal_vs_truth[joint]["dmass_pct"],
                "nominal_com_err_vs_truth_mm": nominal_vs_truth[joint]["dcom_mm"],
                "nominal_Ic_err_vs_truth_pct": nominal_vs_truth[joint]["dIc_pct"],
            }
        )
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(out / "urdf_delta.csv", index=False, float_format="%.5g")
    md = [
        "| link of | mass nominal -> identified (truth) [kg] | d mass | COM shift [mm] (dx, dy, dz) | d inertia@COM | "
        "identified err vs truth: mass / COM / inertia | nominal err vs truth: mass / COM / inertia |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in delta_rows:
        md.append(
            f"| {row['link_of']} | {row['mass_nominal']:.3f} -> {row['mass_identified']:.3f} ({row['mass_truth']:.3f}) "
            f"| {row['dmass_vs_nominal_pct']:+.1f} % | {row['dcom_vs_nominal_mm']:.1f} {tuple(row['dcom_xyz_vs_nominal_mm'])} "
            f"| {row['dIc_vs_nominal_pct']:.0f} % "
            f"| {row['mass_err_vs_truth_pct']:+.1f} % / {row['com_err_vs_truth_mm']:.0f} mm / {row['Ic_err_vs_truth_pct']:.0f} % "
            f"| {row['nominal_mass_err_vs_truth_pct']:+.1f} % / {row['nominal_com_err_vs_truth_mm']:.0f} mm / {row['nominal_Ic_err_vs_truth_pct']:.0f} % |"
        )
    (out / "urdf_delta.md").write_text("\n".join(md) + "\n")

    # validation metrics table
    vrows = []
    for m, s in scores.items():
        for j, joint in enumerate(JOINTS):
            vrows.append(
                {
                    "model": m,
                    "joint": joint,
                    "train_rmse_meas_nm": (
                        float(train_scores[m]["rmse_meas"][j])
                        if m in train_scores
                        else None
                    ),
                    "heldout_rmse_meas_nm": float(s["rmse_meas"][j]),
                    "heldout_rmse_true_nm": float(s["rmse_true"][j]),
                    "heldout_nrmse_true_pct": float(s["nrmse_true_pct"][j]),
                    "heldout_bias_nm": float(s["bias"][j]),
                    "heldout_peak_nm": float(s["peak"][j]),
                    "heldout_low_speed_rmse_nm": float(s["low_speed_rmse"][j]),
                }
            )
    vdf = pd.DataFrame(vrows)
    vdf.to_csv(out / "validation_metrics.csv", index=False, float_format="%.5g")

    noise_sigma = ft.manifest()["effort_sigma_nm"]
    summary = {
        "data": {
            "fixture": "data/friction_truth (friction_truth.py)",
            "rows": {
                "train": len(train["t"]),
                "tuning": len(tuning["t"]),
                "validation": len(val["t"]),
            },
            "effort_noise_sigma_nm": noise_sigma,
            "low_speed_threshold_rad_s": LOW_SPEED,
        },
        "tuned_widths": {"smooth": smooth_spec, "stribeck": stribeck_spec},
        "tuning_grid": {"smooth": smooth_rows, "stribeck": stribeck_rows},
        "overall_heldout": {
            m: {
                "mean_nrmse_true_pct": float(np.mean(s["nrmse_true_pct"])),
                "max_rmse_true_nm": float(np.max(s["rmse_true"])),
                "mean_low_speed_rmse_nm": float(np.mean(s["low_speed_rmse"])),
            }
            for m, s in scores.items()
        },
        "fit": {
            m: {
                "runtime_s": r["runtime_s"],
                "solver": r["solver"],
                "n_parameters": len(r["theta"]),
            }
            for m, r in results.items()
        },
        "parity": parity,
        "error_decomposition_heldout": decomposition,
        "selected_model": best,
        "mass_ratio_bounds": results[best]["ident"]
        .identif_config["physical_fit"]
        .get("mass_ratio_bounds"),
        "prior_weight": results[best]["ident"]
        .identif_config["physical_fit"]
        .get("prior_weight"),
    }
    (out / "metrics.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n"
    )

    plot_rmse(scores, out / "plots" / "heldout_nrmse_per_joint.png")
    plot_timeseries(val, preds, out / "plots" / "heldout_effort_timeseries.png")
    plot_friction_curves(results, out / "plots" / "friction_curves.png")
    plot_residual_vs_velocity(val, preds, out / "plots" / "residual_vs_velocity.png")
    plot_tuning(stribeck_rows, out / "plots" / "stribeck_tuning_grid.png")
    plot_urdf_delta(delta_nominal, delta_truth, out / "plots" / "urdf_delta.png")

    print(json.dumps(summary["overall_heldout"], indent=2))
    print(json.dumps(parity, indent=2))
    print("widths:", smooth_spec, stribeck_spec)
    if args.publish:
        publish(out)
        print(f"published to {DOCS}")
    print(f"outputs in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
