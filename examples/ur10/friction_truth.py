"""UR10 known-truth fixture with joint friction and rotor inertia.

Extends the rigid-body truth fixture (``identification_truth.py``, #21) with a
drivetrain, so smooth friction models can be judged against a known answer:

    tau = RNEA_truth(q, dq, ddq) + Ia * ddq
          + (Fc + dFs * exp(-(dq / v_s)^2)) * tanh(dq / eps) + Fv * dq

The link inertias and the train/validation trajectories are the rigid fixture's
(``data/truth``). A third trajectory, ``tuning``, is a Fourier series from a
disjoint seed range; it is only used to choose the friction smoothing widths,
never to fit. The truth friction is a smooth Stribeck curve with a narrow
``eps``, so none of the candidate models (sign Coulomb, tanh Coulomb with a
tuned width, smooth Stribeck with tuned widths) contains it exactly.

Noise (drawn at load time from ``numpy.random.RandomState(seed)``, never stored):
effort 1 % of each joint's noise-free training effort RMS, position 1e-5 rad,
velocity 2e-3 rad/s, acceleration 5e-2 rad/s^2 (white, per sample).

    python friction_truth.py --write   # regenerate data/friction_truth
    python friction_truth.py           # check the committed fixture
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
project_root = HERE.parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from examples.ur10 import identification_truth as rigid  # noqa: E402
from figaroh.tools.friction import friction_torque  # noqa: E402

FIXTURE_DIR = HERE / "data" / "friction_truth"
JOINTS = rigid.JOINTS
FIXTURE_VERSION = 1

# Joint-side equivalent drivetrain of the truth (illustrative magnitudes for a
# harmonic-drive arm of this size; not UR10 datasheet values).
TRUTH_DRIVETRAIN = {
    "coulomb_nm": [6.0, 6.0, 4.0, 1.2, 1.2, 1.2],
    "stribeck_delta_nm": [3.0, 3.0, 2.0, 0.5, 0.5, 0.5],
    "viscous_nm_s_per_rad": [4.0, 4.0, 2.5, 0.6, 0.6, 0.6],
    "reflected_inertia_kg_m2": [1.2, 1.2, 0.6, 0.08, 0.08, 0.08],
    "epsilon_rad_s": 0.005,
    "v_s_rad_s": 0.08,
}
TUNING = {
    "kind": "fourier",
    "fundamental_hz": 0.125,
    "harmonics": 5,
    "candidate_seeds": list(range(300, 320)),
    "select": "first",
}
NOISE = {
    "effort_fraction": 0.01,
    "position_rad": 1e-5,
    "velocity_rad_s": 2e-3,
    "acceleration_rad_s2": 5e-2,
}
SEEDS = {"train": 101, "tuning": 301, "validation": 201}
SPLITS = ("train", "tuning", "validation")


def truth_friction(dq: np.ndarray) -> np.ndarray:
    d = TRUTH_DRIVETRAIN
    return friction_torque(
        dq,
        d["viscous_nm_s_per_rad"],
        d["coulomb_nm"],
        d["stribeck_delta_nm"],
        "smooth_stribeck",
        d["epsilon_rad_s"],
        d["v_s_rad_s"],
    )


def truth_effort(truth_model, q, dq, ddq) -> dict:
    rb = rigid.rnea(truth_model, q, dq, ddq)
    ia = np.array(TRUTH_DRIVETRAIN["reflected_inertia_kg_m2"]) * ddq
    fr = truth_friction(dq)
    return {"tau": rb + ia + fr, "rigid": rb, "inertia": ia, "friction": fr}


def _tuning_trajectory(truth_model, checker) -> dict:
    rejected = {}
    for seed in TUNING["candidate_seeds"]:
        defn = rigid.fourier(TUNING, seed)
        reason = rigid.infeasible(defn, truth_model, checker)
        if not reason:
            q, dq, ddq = rigid.trajectory_at(defn, rigid.sample_times(defn))
            tau = truth_effort(truth_model, q, dq, ddq)["tau"]
            if np.any(
                np.abs(tau) > rigid.TORQUE_FRACTION * np.array(rigid.TORQUE_LIMIT)
            ):
                reason = "torque (with drivetrain)"
        if reason:
            rejected.setdefault(reason, []).append(seed)
            continue
        return {"definition": defn, "seed": seed, "rejected_seeds": rejected}
    raise RuntimeError(f"no feasible tuning trajectory: {rejected}")


def generate(out_dir: Path = FIXTURE_DIR) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_model = rigid.truth_model()
    motion = {s: rigid.read_split(s) for s in ("train", "validation")}
    tuning = _tuning_trajectory(truth_model, rigid.CollisionChecker())
    t = rigid.sample_times(tuning["definition"])
    q, dq, ddq = rigid.trajectory_at(tuning["definition"], t)
    motion["tuning"] = {"t": t, "q": q, "dq": dq, "ddq": ddq}

    parts, files = {}, {}
    for split in SPLITS:
        m = motion[split]
        eff = truth_effort(truth_model, m["q"], m["dq"], m["ddq"])
        limit = rigid.TORQUE_FRACTION * np.array(rigid.TORQUE_LIMIT)
        if np.any(np.abs(eff["tau"]) > limit):
            raise RuntimeError(
                f"{split}: effort with drivetrain exceeds the torque limit"
            )
        df = pd.DataFrame({"t": m["t"]})
        for key, value in zip(rigid.columns(), (m["q"], m["dq"], m["ddq"], eff["tau"])):
            df[rigid.columns()[key]] = value
        path = out_dir / f"{split}.csv"
        df.to_csv(path, index=False, float_format=rigid.FLOAT_FORMAT)
        files[f"{split}.csv"] = rigid.sha256(path)
        parts[split] = {
            k: dict(zip(JOINTS, np.sqrt(np.mean(v**2, axis=0)).round(6).tolist()))
            for k, v in eff.items()
        }
        parts[split]["rows"] = int(len(m["t"]))
        parts[split]["low_speed_fraction"] = dict(
            zip(JOINTS, np.mean(np.abs(m["dq"]) < 0.05, axis=0).round(4).tolist())
        )
        parts[split]["velocity_reversals"] = dict(
            zip(JOINTS, (np.diff(np.sign(m["dq"]), axis=0) != 0).sum(0).tolist())
        )

    effort_rms = np.sqrt(
        np.mean(
            pd.read_csv(out_dir / "train.csv")[rigid.columns()["tau"]].to_numpy() ** 2,
            axis=0,
        )
    )
    manifest = {
        "fixture_version": FIXTURE_VERSION,
        "generator": "examples/ur10/friction_truth.py",
        "rigid_fixture": "data/truth (identification_truth.py): link inertias, train and validation motion",
        "truth_urdf": "data/truth/ur10_truth.urdf",
        "truth_drivetrain": TRUTH_DRIVETRAIN,
        "model": "tau = RNEA_truth + Ia*ddq + (Fc + dFs*exp(-(dq/v_s)^2))*tanh(dq/eps) + Fv*dq",
        "splits": {
            "train": "fit only",
            "tuning": f"choose friction widths only; Fourier seed {tuning['seed']}",
            "validation": "held out; never used to fit, select or tune",
        },
        "tuning_selection": {k: v for k, v in tuning.items() if k != "definition"},
        "tuning_definition": tuning["definition"],
        "noise": dict(
            NOISE,
            seeds=SEEDS,
            generator="numpy.random.RandomState(seed): effort, position, velocity, acceleration draws (n, 6) each",
        ),
        "effort_sigma_nm": dict(
            zip(JOINTS, (NOISE["effort_fraction"] * effort_rms).tolist())
        ),
        "effort_rms_by_part_nm": parts,
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out_dir / "truth_drivetrain.yaml").write_text(
        yaml.safe_dump(
            {
                "model": "smooth_stribeck",
                "joint_names": JOINTS,
                **{k: v for k, v in TRUTH_DRIVETRAIN.items()},
            },
            sort_keys=False,
        )
    )
    return manifest


def manifest() -> dict:
    return json.loads((FIXTURE_DIR / "manifest.json").read_text())


def load_split(split: str, noise: bool = True) -> dict:
    """One split as the estimator sees it (noise from the split's seed)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    data = rigid.read_split(split, FIXTURE_DIR)
    out = {k: data[k].copy() for k in ("t", "q", "dq", "ddq", "tau")}
    out["tau_true"] = data["tau"].copy()
    out["dq_true"] = data["dq"].copy()
    if noise:
        n = len(data["t"])
        rng = np.random.RandomState(SEEDS[split])
        sigma = np.array([manifest()["effort_sigma_nm"][j] for j in JOINTS])
        out["tau"] = out["tau"] + rng.standard_normal((n, 6)) * sigma
        out["q"] = out["q"] + rng.standard_normal((n, 6)) * NOISE["position_rad"]
        out["dq"] = out["dq"] + rng.standard_normal((n, 6)) * NOISE["velocity_rad_s"]
        out["ddq"] = (
            out["ddq"] + rng.standard_normal((n, 6)) * NOISE["acceleration_rad_s2"]
        )
    return out


def check() -> list:
    problems = []
    m = manifest()
    for name, digest in m["files"].items():
        if rigid.sha256(FIXTURE_DIR / name) != digest:
            problems.append(f"{name}: checksum differs from the manifest")
    truth_model = rigid.truth_model()
    for split in SPLITS:
        d = rigid.read_split(split, FIXTURE_DIR)
        tau = truth_effort(truth_model, d["q"], d["dq"], d["ddq"])["tau"]
        err = float(np.abs(tau - d["tau"]).max())
        if err > 1e-9:
            problems.append(
                f"{split}: stored effort differs from the truth model by {err:.3g}"
            )
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="regenerate the fixture")
    args = parser.parse_args(argv)
    if args.write:
        m = generate()
        print(
            json.dumps(
                {"tuning_seed": m["tuning_selection"]["seed"], "files": m["files"]},
                indent=2,
            )
        )
    problems = check()
    for p in problems:
        print("PROBLEM:", p)
    if not problems:
        print(f"friction truth fixture OK ({FIXTURE_DIR})")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
