# UR10 identification with smooth friction (known truth)

How accurately does FIGAROH identify an arm whose joint effort includes rotor inertia and
nonlinear friction, and which friction model should be fitted? This study answers that on
simulated UR10 data with a known truth. It is a software benchmark, not evidence about a
physical arm.

```bash
cd examples/ur10
python friction_truth.py            # check the fixture (--write regenerates it)
python friction_study.py --publish  # ~1 min; writes results/friction_study, copies this folder's files
python friction_study.py --no-mass-bounds   # comparison run: results/friction_study_unbounded
```

## Data

`data/friction_truth` (generator `friction_truth.py`). Link inertias, training motion
(optimised splines, 2400 samples at 100 Hz) and held-out motion (Fourier, 800 samples) come
from the rigid truth fixture (`data/truth`). A third Fourier trajectory, `tuning` (800
samples, seed 307), is only used to choose the friction widths. The truth effort is

    tau = RNEA_truth(q, dq, ddq) + Ia * ddq + (Fc + dFs * exp(-(dq/v_s)^2)) * tanh(dq/eps) + Fv * dq

| joint | Fc [N·m] | dFs [N·m] | Fv [N·m·s/rad] | Ia [kg·m²] |
|---|---|---|---|---|
| shoulder_pan, shoulder_lift | 6.0 | 3.0 | 4.0 | 1.2 |
| elbow | 4.0 | 2.0 | 2.5 | 0.6 |
| wrist_1..3 | 1.2 | 0.5 | 0.6 | 0.08 |

The truth uses eps = 0.005 rad/s and v_s = 0.08 rad/s. None of the candidate models contains
this curve exactly. Noise is added at load time from seeded draws:
- effort: 1 % of each joint's training effort RMS (0.10, 0.39, 0.28, 0.033, 0.014, 0.014 N·m);
- position: 1e-5 rad;
- velocity: 2e-3 rad/s;
- acceleration: 5e-2 rad/s².

Friction is 30-100 % of the wrist effort RMS. On held-out data, ignoring the drivetrain
costs 60 % nRMSE.

## Method

FIGAROH `select_stage: physical_fit` (direct LMI fit, cvxopt with QICS as the declared
second solver), config `config/ur10_friction_study.yaml`:
- rotor inertia and friction fitted (`model_components`);
- `problem.friction_model` set per candidate (core: `figaroh.tools.friction`);
- `nonnegative_extras: true`: Fc, dFs, Fv, Ia >= 0;
- `mass_ratio_bounds: [0.7, 1.3]` around the nominal URDF;
- `prior_weight: 1e-2` towards the nominal URDF.

`prior_weight` was chosen on the tuning split from 1e-4 to 10. At the upstream default
(1e-6) the eliminated shoulder_lift mass drifted to 60-300 kg to satisfy the LMIs.

Candidates:

| model | friction | extra parameters | widths (tuning split) |
|---|---|---|---|
| nominal | none (URDF as is) | - | - |
| rigid_only | none, no rotor inertia | 60 inertial | - |
| sign | Fc·sign(v) + Fv·v, + Ia | 78 | - |
| smooth | Fc·tanh(v/eps) + Fv·v, + Ia | 78 | eps 0.005 (grid 0.005-0.1, floor 2.5x velocity noise) |
| stribeck | (Fc + dFs·exp(-(v/v_s)²))·tanh(v/eps) + Fv·v, + Ia | 84 | eps 0.01, v_s 0.08 (5x5 grid) |

Rejected grid fits are recorded and never selected. A rejected fit means cvxopt broke down
and the QICS answer missed the -1e-8 pseudo-inertia tolerance.

## Held-out accuracy (validation split, never used to fit, select or tune)

RMSE of the prediction against the noise-free true effort [N·m]:

| joint | nominal | rigid_only | sign | smooth | **stribeck** | noise σ |
|---|---|---|---|---|---|---|
| shoulder_pan | 8.565 | 8.692 | 1.544 | 0.777 | **0.447** | 0.104 |
| shoulder_lift | 10.523 | 8.847 | 3.383 | 1.780 | **1.025** | 0.387 |
| elbow | 6.102 | 5.799 | 1.687 | 1.375 | **0.531** | 0.283 |
| wrist_1 | 2.064 | 1.922 | 0.343 | 0.175 | **0.132** | 0.033 |
| wrist_2 | 1.785 | 1.877 | 0.262 | 0.138 | **0.079** | 0.014 |
| wrist_3 | 1.652 | 1.595 | 0.420 | 0.141 | **0.096** | 0.014 |

The same errors as nRMSE (RMSE / true effort RMS), in %:

| joint | nominal | rigid_only | sign | smooth | **stribeck** |
|---|---|---|---|---|---|
| shoulder_pan | 68.8 | 69.8 | 12.4 | 6.2 | **3.6** |
| shoulder_lift | 18.6 | 15.6 | 6.0 | 3.1 | **1.8** |
| elbow | 19.6 | 18.6 | 5.4 | 4.4 | **1.7** |
| wrist_1 | 51.6 | 48.1 | 8.6 | 4.4 | **3.3** |
| wrist_2 | 105.4 | 110.8 | 15.5 | 8.2 | **4.6** |
| wrist_3 | 100.8 | 97.3 | 25.6 | 8.6 | **5.9** |
| **mean** | 60.8 | 60.0 | 12.2 | 5.8 | **3.5** |

Low speed (|dq| < 0.05 rad/s): the mean RMSE over joints is 4.81 for nominal, 2.50 for sign,
1.37 for smooth and 1.06 N·m for stribeck. Held-out bias stays within ±0.42 N·m for
stribeck (±1.09 for sign).

The peak error stays at 4-7 N·m on the shoulder and elbow for every friction model. These
peaks are single samples at velocity reversals, where the truth's eps (0.005) is sharper than
the fitted one.

![held-out nRMSE](plots/heldout_nrmse_per_joint.png)
![held-out effort](plots/heldout_effort_timeseries.png)
![error vs velocity](plots/residual_vs_velocity.png)

### What carries the remaining error (stribeck)

The prediction splits into an inertial part (links + rotor) and a friction part. Rotor
inertia is counted with the links because the pan and lift rotor inertias are collinear with
their link's inertia about the joint axis. Held-out RMSE against the truth's parts [N·m]:

| | pan | lift | elbow | wrist_1 | wrist_2 | wrist_3 |
|---|---|---|---|---|---|---|
| inertial | 0.27 | 0.52 | 0.35 | 0.077 | 0.068 | 0.071 |
| friction | 0.25 | 0.71 | 0.28 | 0.083 | 0.029 | 0.052 |
| (sign model, friction) | 1.18 | 3.23 | 1.34 | 0.23 | 0.19 | 0.39 |

## Friction and rotor inertia recovered

| joint | Fc truth / sign / smooth / stribeck | dFs truth / stribeck | Fv truth / stribeck | Ia truth / stribeck |
|---|---|---|---|---|
| shoulder_pan | 6.0 / 5.50 / 7.02 / 5.92 | 3.0 / 3.42 | 4.0 / 4.07 | 1.2 / 0.12 * |
| shoulder_lift | 6.0 / 0.88 / 3.78 / 5.71 | 3.0 / 0.00 | 4.0 / 4.40 | 1.2 / 0.01 * |
| elbow | 4.0 / 3.18 / 4.90 / 3.83 | 2.0 / 2.57 | 2.5 / 2.80 | 0.6 / 0.50 |
| wrist_1 | 1.2 / 1.07 / 1.42 / 1.16 | 0.5 / 0.70 | 0.6 / 0.61 | 0.08 / 0.078 |
| wrist_2 | 1.2 / 1.01 / 1.38 / 1.19 | 0.5 / 0.63 | 0.6 / 0.62 | 0.08 / 0.087 |
| wrist_3 | 1.2 / 0.67 / 1.36 / 1.21 | 0.5 / 0.69 | 0.6 / 0.62 | 0.08 / 0.072 |

\* Not separable from the link inertia about the same axis: the rotor inertia goes into the
link instead, and the prediction is unaffected.

The sign model forces a discontinuous step and compensates with large viscous terms (lift Fv
12.6 vs 4.0). On shoulder_lift, the Stribeck excess hits its zero bound and Fc absorbs it.
The data has few low-speed lift samples, because gravity dominates that joint.

![friction curves](plots/friction_curves.png)
![tuning grid](plots/stribeck_tuning_grid.png)

## Identified URDF: which link inertials changed

Exported `identified.urdf` (stribeck) against the nominal URDF and the truth (`urdf_delta.md`):

| link of | mass nominal → identified (truth) [kg] | Δ mass | COM shift [mm] (dx, dy, dz) | Δ inertia@COM | identified err vs truth: mass / COM / inertia | nominal err vs truth |
|---|---|---|---|---|---|---|
| shoulder_pan | 7.778 → 7.778 (9.279) | 0.0 % | 0.0 | 1 % | -16.2 % / 50 mm / 17 % | -16.2 % / 50 mm / 17 % |
| shoulder_lift | 12.930 → 12.930 (13.118) | 0.0 % | 124.1 (123.3, 14.3, 0.0) | 247 % | -1.4 % / 94 mm / 164 % | -1.4 % / 33 mm / 29 % |
| elbow | 3.870 → 5.031 (2.998) | +30.0 % | 131.8 (129.9, 13.3, 17.7) | 159 % | +67.8 % / 121 mm / 131 % | +29.1 % / 26 mm / 37 % |
| wrist_1 | 1.960 → 1.372 (1.991) | -30.0 % | 6.6 (4.3, -5.0, 0.0) | 1548 % | -31.1 % / 42 mm / 1411 % | -1.5 % / 44 mm / 11 % |
| wrist_2 | 1.960 → 2.500 (1.765) | +27.6 % | 17.5 (-17.4, -0.2, 2.0) | 199 % | +41.7 % / 51 mm / 239 % | +11.1 % / 59 mm / 16 % |
| wrist_3 | 0.474 → 0.425 (0.433) | -10.4 % | 144.8 (-12.5, -28.1, -141.5) | 82 % | -2.0 % / 121 mm / 82 % | +9.4 % / 27 mm / 7 % |

![URDF delta](plots/urdf_delta.png)

The largest changes are:
- the elbow mass, at the +30 % bound;
- the wrist_1 mass, at the -30 % bound;
- the COM along the forearm/upper arm (x of lift and elbow, 124-132 mm);
- the wrist_3 COM along z (142 mm);
- the wrist_1 rotational inertia (small in absolute terms).

These changes are mostly not toward the truth. Compared with the nominal URDF's errors:
- mass errors grow on the elbow, wrist_1 and wrist_2, and shrink only on wrist_3;
- COM errors grow on lift, elbow and wrist_3, and shrink slightly on wrist_1 and wrist_2;
- inertia-at-COM errors grow on every link except pan, which is unchanged.

Joint torques determine
only the base-parameter combinations, for example `mx_lift - 0.6127·(m_elbow + m_wrist...)`.
Moving mass between the elbow and the wrists while shifting the lift COM leaves every torque
unchanged.

The physically consistent fit picks one member of that family near the nominal prior. It is
the right model for RNEA torque prediction, which is the purpose here. It is not a measurement
of individual link masses or COMs.

The mass bounds limit the drift. Without them (`results/friction_study_unbounded`) the elbow
mass goes +128 % (truth -23 %), wrist_1 goes -97 %, and the lift COM moves 251 mm. Held-out
accuracy is the same within 0.04 % nRMSE.

To pin individual links you need extra information, for example:
- a known payload (Gautier & Briot 2012);
- weighed or CAD-trusted link masses as tighter bounds;
- base-frame force/torque sensing.

## Export and runtime parity

For each fitted model, `identified.urdf` holds the inertials only and `drivetrain.yaml` is
the authoritative runtime friction and rotor-inertia sidecar. URDF `<dynamics>` cannot
express tanh/Stribeck, so friction is not written there.

| model | URDF RNEA vs fit [N·m] | URDF + sidecar runtime vs in-memory fit [N·m] |
|---|---|---|
| rigid_only | 7.1e-11 | 5.7e-11 |
| sign | 9.2e-11 | 6.7e-11 |
| smooth | 7.6e-11 | 6.3e-11 |
| stribeck | 1.4e-10 | 1.2e-10 |

The runtime model is built independently from the files: Pinocchio RNEA of the reloaded URDF
+ `Ia * ddq` + the sidecar friction. Nothing from the fit in memory is used.

Solvers: cvxopt optimal for rigid_only, smooth and stribeck. For sign, cvxopt broke down
(math domain error) and the declared second solver QICS returned an optimal, feasible
solution. Each fit takes about 1.5 s.

## Limitations

- Simulated data with a known model; no hardware claim. Real data adds torque-scale error,
  temperature and load dependent friction, transmission compliance and timing.
- The truth friction family (tanh Stribeck) favours the Stribeck candidate. On real data, keep
  it only if held-out data shows the gain (handoff §4.3).
- Velocity and acceleration noise are white. Filtered differentiation adds delay and
  correlation that this fixture does not have.
- `figaroh.tools.randomdata` (random-data base-parameter helper) still simulates sign friction.
  The regressor, prediction, physical fit and export use the configured basis.
- Files: `metrics.json`, `validation_metrics.csv`, `friction_params.csv`, `urdf_delta.csv/.md`,
  `models/stribeck/{identified.urdf, drivetrain.yaml, parameters.csv}`.
