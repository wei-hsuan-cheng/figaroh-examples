"""UR10 friction-truth fixture and the smooth friction identification (core
``friction_model``, ``nonnegative_extras``, ``mass_ratio_bounds``)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("figaroh.tools.friction")

from examples.ur10 import friction_study as fs  # noqa: E402
from examples.ur10 import friction_truth as ft  # noqa: E402

STRIBECK = {"type": "smooth_stribeck", "epsilon": 0.01, "v_s": 0.08}


def test_fixture_matches_its_manifest_and_truth_model():
    assert ft.check() == []


def test_noise_is_seeded_and_splits_are_disjoint():
    a, b = ft.load_split("validation"), ft.load_split("validation")
    np.testing.assert_array_equal(a["tau"], b["tau"])
    assert not np.array_equal(a["tau"], a["tau_true"])
    sizes = {s: len(ft.load_split(s, noise=False)["t"]) for s in ft.SPLITS}
    assert sizes == {"train": 2400, "tuning": 800, "validation": 800}


@pytest.fixture(scope="module")
def stribeck_fit():
    return fs.fit("stribeck", STRIBECK)


def test_stribeck_fit_predicts_heldout_effort(stribeck_fit):
    val = ft.load_split("validation")
    s = fs.score(fs.predict(stribeck_fit, val), val)
    # measured: 1.7-5.9 % per joint (docs/development/ur10-friction-study)
    assert np.all(s["nrmse_true_pct"] < 8.0), s["nrmse_true_pct"]
    th = stribeck_fit["theta"]
    extras = [v for k, v in th.items() if k.startswith(("fv_", "fs_", "fst_", "Ia_"))]
    assert min(extras) >= -1e-6
    nominal = fs.make_identification(STRIBECK).standard_parameter
    for joint in fs.JOINTS:
        ratio = th[f"m_{joint}"] / nominal[f"m_{joint}"]
        assert 0.7 - 1e-6 <= ratio <= 1.3 + 1e-6


def test_export_and_runtime_model_reproduce_the_fit(stribeck_fit, tmp_path):
    exp = fs.export(stribeck_fit, tmp_path)
    assert exp["urdf_parity_nm"] < 1e-6
    side = yaml.safe_load(exp["sidecar"].read_text())
    assert (
        side["joint_parameters"][fs.JOINTS[0]]["friction"]["model"] == "smooth_stribeck"
    )
    val = ft.load_split("validation")
    rt = fs.runtime_effort(exp["urdf"], exp["sidecar"], val)
    np.testing.assert_allclose(rt, fs.predict(stribeck_fit, val), atol=1e-6)
