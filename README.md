# Quadruped-PyMPC — Convex MPC Extension

This repository is a fork of [iit-DLSLab/Quadruped-PyMPC](https://github.com/iit-DLSLab/Quadruped-PyMPC).

## What I did

Implemented a **Convex MPC controller** for quadruped locomotion on top of the existing Acados NMPC framework, as part of the Clemson DyCo-AI lab intro project.

The controller is based on the **Single Rigid Body Dynamics (SRBD)** convex MPC formulation from:

> Di Carlo et al., *"Dynamic Locomotion in the MIT Cheetah 3 Through Convex Model-Predictive Control"*, IROS 2018.

### Key contributions

- **`quadruped_pympc/controllers/gradient/convex_mpc/convex_mpc.py`** — Full OSQP-based Convex MPC implementation
  - 13-state SRBD model: position, linear velocity, Euler angles, angular velocity, gravity
  - 12-input GRF (ground-reaction forces) at FL/FR/RL/RR feet
  - Linearised friction cone constraints
  - Swing feet zeroed via variable bounds (fixed QP structure across timesteps)
  - Terminal cost via discrete-time algebraic Riccati equation (DARE)
- **`quadruped_pympc/config.py`** — Added `convex_mpc` as a selectable controller type
- **`quadruped_pympc/interfaces/srbd_controller_interface.py`** — Wired `ConvexMPC` into the controller dispatch
- **`simulation/validate_convex_mpc.py`** — Headless validation script (trot + walk gaits, plots GRF and body tracking)

### Verification

Gravity balance in full stance: **241.7 N ≈ mg** for Go1 (12.019 kg × 9.81 m/s²) ✓

---

## Setup

### 1. Install dependencies

```bash
conda env create -f installation/mamba_environment.yml
conda activate quadruped_pympc_env
git submodule update --init --recursive
pip install osqp
pip install -e .
```

### 2. Set the robot and controller in `quadruped_pympc/config.py`

```python
robot = 'go1'                          # target robot
mpc_params['type'] = 'convex_mpc'     # use the Convex MPC controller
```

---

## Commands

### Run the MuJoCo simulation

```bash
conda activate quadruped_pympc_env
python3 simulation/simulation.py
```

Keyboard controls during simulation:
- `Arrow Up / Down` — forward / backward velocity
- `Arrow Left / Right` — yaw velocity
- `Ctrl` — zero all velocities
- Mouse drag — apply external disturbance

### Run the Convex MPC validation script (headless)

Runs trot and walk gaits, saves GRF and body-tracking plots to `simulation/results/`.

```bash
conda activate quadruped_pympc_env
python simulation/validate_convex_mpc.py
```

### Switch back to the original Acados NMPC

In `quadruped_pympc/config.py`, change:

```python
mpc_params['type'] = 'nominal'        # or 'collaborative', 'sampling', etc.
```

---

## Docker (alternative)

```bash
docker compose build
docker compose up -d
docker compose exec pympc bash
python3 simulation/simulation.py
```

---

## Dependencies added

| Package | Purpose |
|---------|---------|
| `osqp` | QP solver for the Convex MPC |
| `scipy` | DARE (terminal cost), sparse matrix tools |

Install: `pip install osqp scipy`
