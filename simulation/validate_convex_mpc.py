"""Validation script for the Convex MPC controller.

Runs two gaits (trot + crawl/walk) headlessly, records body tracking
and ground-reaction forces, then saves publication-ready plots to
simulation/results/.

Usage:
    cd Quadruped-PyMPC
    python simulation/validate_convex_mpc.py
"""
import copy
import pathlib
import sys
import time

import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ---- make sure the package is importable even if not installed ----
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import quadruped_pympc.config as cfg

# Force convex_mpc for this script regardless of config
cfg.mpc_params["type"] = "convex_mpc"

from gym_quadruped.quadruped_env import QuadrupedEnv
from gym_quadruped.utils.quadruped_utils import LegsAttr
from quadruped_pympc.quadruped_pympc_wrapper import QuadrupedPyMPC_Wrapper
from quadruped_pympc.helpers.quadruped_utils import GaitType

# ---------------------------------------------------------------------------
# Helper: run one episode and return recorded arrays
# ---------------------------------------------------------------------------

def run_episode(gait: str, forward_vel: float, duration_s: float = 6.0):
    """Run one headless episode.

    Args:
        gait:        'trot' or 'crawl'
        forward_vel: reference forward velocity [m/s]
        duration_s:  episode length [s]

    Returns:
        dict with numpy arrays for every logged quantity.
    """
    # ---- per-gait config overrides ----------------------------------------
    cfg.simulation_params["gait"] = gait
    gait_p = cfg.simulation_params["gait_params"][gait]
    cfg.mpc_params["type"] = "convex_mpc"

    sim_dt     = cfg.simulation_params["dt"]
    n_steps    = int(duration_s / sim_dt)
    hip_height = cfg.hip_height

    env = QuadrupedEnv(
        robot=cfg.robot,
        scene="flat",
        sim_dt=sim_dt,
        ref_base_lin_vel=np.array([forward_vel, forward_vel]) * hip_height,
        ref_base_ang_vel=0.0,
        ground_friction_coeff=0.8,
        base_vel_command_type="forward",
        state_obs_names=(),
    )
    env.mjModel.opt.gravity[2] = -cfg.gravity_constant
    if cfg.qpos0_js is not None:
        env.mjModel.qpos0 = np.concatenate((env.mjModel.qpos0[:7], cfg.qpos0_js))
    env.reset(random=False)

    wrapper = QuadrupedPyMPC_Wrapper(
        initial_feet_pos=env.feet_pos,
        legs_order=("FL", "FR", "RL", "RR"),
        feet_geom_id=env._feet_geom_id,
        quadrupedpympc_observables_names=(
            "ref_base_height", "ref_base_angles",
            "nmpc_GRFs", "nmpc_footholds", "swing_time",
        ),
    )

    # torque bookkeeping (mirrors simulation.py)
    tau = LegsAttr(*[np.zeros((env.mjModel.nv, 1)) for _ in range(4)])
    tau_limits = LegsAttr(
        FL=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.FL] * 0.9,
        FR=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.FR] * 0.9,
        RL=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.RL] * 0.9,
        RR=env.mjModel.actuator_ctrlrange[env.legs_tau_idx.RR] * 0.9,
    )

    # ---- storage arrays ---------------------------------------------------
    t_log        = []
    pos_log      = []   # actual CoM position
    vel_log      = []   # actual CoM linear velocity
    euler_log    = []   # actual roll/pitch/yaw
    ref_pos_log  = []   # reference position (z-component most relevant)
    ref_vel_log  = []   # reference linear velocity
    grf_log      = []   # [FL_x, FL_y, FL_z, FR_x,…]  from MPC output
    grf_sim_log  = []   # actual GRF from MuJoCo contact forces

    for step in tqdm(range(n_steps), desc=f"  {gait:5s} {forward_vel:.1f}m/s", leave=False):
        # ---- read env state -----------------------------------------------
        feet_pos      = env.feet_pos(frame="world")
        feet_vel      = env.feet_vel(frame="world")
        hip_pos       = env.hip_positions(frame="world")
        base_lin_vel  = env.base_lin_vel(frame="world")
        base_ang_vel  = env.base_ang_vel(frame="base")
        base_ori      = env.base_ori_euler_xyz
        base_pos      = copy.deepcopy(env.base_pos)
        com_pos       = copy.deepcopy(env.base_pos)
        qpos          = env.mjData.qpos
        qvel          = env.mjData.qvel
        legs_qvel_idx = env.legs_qvel_idx
        legs_qpos_idx = env.legs_qpos_idx
        # joints_pos mirrors simulation.py convention (uses qvel indices)
        joints_pos    = LegsAttr(FL=legs_qvel_idx.FL, FR=legs_qvel_idx.FR,
                                  RL=legs_qvel_idx.RL, RR=legs_qvel_idx.RR)
        feet_jac      = env.feet_jacobians(frame="world", return_rot_jac=False)
        feet_jac_dot  = env.feet_jacobians_dot(frame="world", return_rot_jac=False)
        legs_mass_mat = env.legs_mass_matrix
        legs_qfrc_pas = env.legs_qfrc_passive
        legs_qfrc_bia = env.legs_qfrc_bias
        inertia       = env.get_base_inertia().flatten()

        ref_lin_vel, ref_ang_vel = env.target_base_vel()

        tau = wrapper.compute_actions(
            com_pos, base_pos, base_lin_vel, base_ori, base_ang_vel,
            feet_pos, hip_pos, joints_pos,
            None,                # heightmaps
            ("FL", "FR", "RL", "RR"),
            sim_dt,
            ref_lin_vel, ref_ang_vel,
            env.step_num,
            qpos, qvel,
            feet_jac, feet_jac_dot, feet_vel,
            legs_qfrc_pas, legs_qfrc_bia, legs_mass_mat,
            legs_qpos_idx, legs_qvel_idx,
            tau, inertia,
            env.mjData.contact,
        )

        for leg in ("FL", "FR", "RL", "RR"):
            mn, mx = tau_limits[leg][:, 0], tau_limits[leg][:, 1]
            tau[leg] = np.clip(tau[leg], mn, mx)

        action = np.zeros(env.mjModel.nu)
        for leg in ("FL", "FR", "RL", "RR"):
            action[env.legs_tau_idx[leg]] = tau[leg]

        state, _, is_term, is_trunc, _ = env.step(action=action)
        ctrl = wrapper.get_obs()

        # ---- log ----------------------------------------------------------
        t_log.append(env.simulation_time)
        pos_log.append(base_pos.copy())
        vel_log.append(base_lin_vel.copy())
        euler_log.append(base_ori.copy())
        ref_pos_log.append(np.array([0.0, 0.0, ctrl["ref_base_height"]]))
        ref_vel_log.append(np.array([ref_lin_vel[0], 0.0, 0.0]))

        nmpc_g = ctrl["nmpc_GRFs"]
        grf_log.append(np.array([
            nmpc_g.FL[0], nmpc_g.FL[1], nmpc_g.FL[2],
            nmpc_g.FR[0], nmpc_g.FR[1], nmpc_g.FR[2],
            nmpc_g.RL[0], nmpc_g.RL[1], nmpc_g.RL[2],
            nmpc_g.RR[0], nmpc_g.RR[1], nmpc_g.RR[2],
        ]))

        # actual vertical GRFs from MuJoCo contact sensor
        _, _, grf_mj = env.feet_contact_state(ground_reaction_forces=True)
        grf_sim_log.append(np.array([
            np.linalg.norm(grf_mj.FL), np.linalg.norm(grf_mj.FR),
            np.linalg.norm(grf_mj.RL), np.linalg.norm(grf_mj.RR),
        ]))

        if is_term or is_trunc:
            print(f"    Episode ended early at step {step}")
            break

    env.close()

    return {
        "t":       np.array(t_log),
        "pos":     np.array(pos_log),
        "vel":     np.array(vel_log),
        "euler":   np.array(euler_log),
        "ref_pos": np.array(ref_pos_log),
        "ref_vel": np.array(ref_vel_log),
        "grf":     np.array(grf_log),
        "grf_sim": np.array(grf_sim_log),
        "gait":    gait,
        "fwd_vel": forward_vel,
        "hip_h":   hip_height,
    }


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

LEG_NAMES   = ["FL", "FR", "RL", "RR"]
LEG_COLORS  = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
GAIT_TITLES = {"trot": "Trot (diagonal pairs)", "crawl": "Walk (crawl, 3-foot stance)"}


def plot_tracking(data: dict, out_path: pathlib.Path):
    """Body position / velocity / orientation tracking plot."""
    t        = data["t"]
    pos      = data["pos"]
    vel      = data["vel"]
    euler    = data["euler"]
    ref_pos  = data["ref_pos"]
    ref_vel  = data["ref_vel"]
    gait     = data["gait"]
    fwd_vel  = data["fwd_vel"]
    hip_h    = data["hip_h"]

    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True)
    fig.suptitle(
        f"Convex MPC – {GAIT_TITLES.get(gait, gait)}  |  "
        f"ref vx = {fwd_vel*hip_h:.2f} m/s",
        fontsize=13, fontweight="bold",
    )

    # Row 0 — position
    labels = ["x [m]", "y [m]", "z [m]"]
    for col in range(3):
        ax = axes[0, col]
        ax.plot(t, pos[:, col],     color="steelblue", lw=1.2, label="actual")
        ax.plot(t, ref_pos[:, col], color="tomato",    lw=1.2, ls="--", label="reference")
        ax.set_ylabel(labels[col])
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[0, 0].set_title("CoM Position")

    # Row 1 — linear velocity
    vlabels = ["vx [m/s]", "vy [m/s]", "vz [m/s]"]
    for col in range(3):
        ax = axes[1, col]
        ax.plot(t, vel[:, col],     color="steelblue", lw=1.2, label="actual")
        ax.plot(t, ref_vel[:, col], color="tomato",    lw=1.2, ls="--", label="reference")
        ax.set_ylabel(vlabels[col])
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_title("CoM Linear Velocity")

    # Row 2 — Euler angles
    elabels = ["roll [rad]", "pitch [rad]", "yaw [rad]"]
    ref_euler = np.zeros_like(euler)   # reference: flat & level (0,0,growing)
    for col in range(3):
        ax = axes[2, col]
        ax.plot(t, euler[:, col],     color="steelblue", lw=1.2, label="actual")
        if col < 2:   # track roll & pitch only
            ax.plot(t, ref_euler[:, col], color="tomato", lw=1.2, ls="--", label="ref=0")
        ax.set_ylabel(elabels[col])
        ax.set_xlabel("time [s]")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)
    axes[2, 0].set_title("Base Orientation (Euler XYZ)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_grf(data: dict, out_path: pathlib.Path):
    """Ground-reaction forces (MPC commands vs MuJoCo simulation)."""
    t       = data["t"]
    grf     = data["grf"]      # (T, 12)  MPC forces
    grf_sim = data["grf_sim"]  # (T,  4)  actual |GRF| per foot
    gait    = data["gait"]
    fwd_vel = data["fwd_vel"]
    hip_h   = data["hip_h"]

    fig, axes = plt.subplots(4, 2, figsize=(13, 10), sharex=True)
    fig.suptitle(
        f"Convex MPC – Ground Reaction Forces  |  {GAIT_TITLES.get(gait, gait)}"
        f"  |  ref vx = {fwd_vel*hip_h:.2f} m/s",
        fontsize=13, fontweight="bold",
    )

    for i, (leg, color) in enumerate(zip(LEG_NAMES, LEG_COLORS)):
        # Left column: MPC-commanded vertical force
        ax_l = axes[i, 0]
        ax_l.plot(t, grf[:, 3*i+2], color=color, lw=1.0)
        ax_l.axhline(0, color="gray", lw=0.7, ls=":")
        ax_l.set_ylabel(f"{leg} Fz [N]")
        ax_l.grid(True, alpha=0.3)
        if i == 0:
            ax_l.set_title("MPC-Commanded Vertical Force (Fz)")

        # Right column: actual |GRF| from MuJoCo
        ax_r = axes[i, 1]
        ax_r.plot(t, grf_sim[:, i], color=color, lw=1.0)
        ax_r.axhline(0, color="gray", lw=0.7, ls=":")
        ax_r.set_ylabel(f"{leg} |GRF| [N]")
        ax_r.grid(True, alpha=0.3)
        if i == 0:
            ax_r.set_title("Actual GRF Magnitude from MuJoCo")

    for col in range(2):
        axes[-1, col].set_xlabel("time [s]")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_grf_horizontal(data: dict, out_path: pathlib.Path):
    """Horizontal GRF components (Fx, Fy) for all four feet."""
    t    = data["t"]
    grf  = data["grf"]
    gait = data["gait"]

    fig, axes = plt.subplots(2, 4, figsize=(15, 5), sharex=True)
    fig.suptitle(
        f"Horizontal GRFs (Fx, Fy) – {GAIT_TITLES.get(gait, gait)}",
        fontsize=12, fontweight="bold",
    )
    for i, (leg, color) in enumerate(zip(LEG_NAMES, LEG_COLORS)):
        axes[0, i].plot(t, grf[:, 3*i],   color=color, lw=1.0)
        axes[0, i].axhline(0, color="gray", lw=0.7, ls=":")
        axes[0, i].set_title(leg)
        axes[0, i].set_ylabel("Fx [N]")
        axes[0, i].grid(True, alpha=0.3)

        axes[1, i].plot(t, grf[:, 3*i+1], color=color, lw=1.0)
        axes[1, i].axhline(0, color="gray", lw=0.7, ls=":")
        axes[1, i].set_ylabel("Fy [N]")
        axes[1, i].set_xlabel("time [s]")
        axes[1, i].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def summary_stats(data: dict) -> dict:
    vel    = data["vel"]
    ref_vx = data["fwd_vel"] * data["hip_h"]
    pos    = data["pos"]
    euler  = data["euler"]
    grf    = data["grf"]

    # Use only the second half (after warm-up)
    half   = len(vel) // 2
    vx_err = np.abs(vel[half:, 0] - ref_vx)
    z_err  = np.abs(pos[half:, 2] - pos[0, 2])   # height deviation from initial

    return {
        "gait":          data["gait"],
        "vx_ref [m/s]":  round(ref_vx, 3),
        "vx_mean [m/s]": round(float(np.mean(vel[half:, 0])), 3),
        "vx_RMSE [m/s]": round(float(np.sqrt(np.mean(vx_err**2))), 3),
        "z_RMSE [m]":    round(float(np.sqrt(np.mean(z_err**2))), 4),
        "roll_max [deg]":  round(float(np.degrees(np.max(np.abs(euler[half:, 0])))), 2),
        "pitch_max [deg]": round(float(np.degrees(np.max(np.abs(euler[half:, 1])))), 2),
        "Fz_peak [N]":   round(float(np.max(grf[half:, [2,5,8,11]])), 1),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    out_dir = pathlib.Path(__file__).parent / "results"
    out_dir.mkdir(exist_ok=True)

    scenarios = [
        ("trot",  0.5),   # trotting at 0.5 × hip_height m/s
        ("crawl", 0.2),   # walking at 0.2 × hip_height m/s
    ]

    all_stats = []
    for gait, fv in scenarios:
        print(f"\n{'='*55}")
        print(f"  Running: {gait.upper()}  forward_vel_factor = {fv}")
        print(f"{'='*55}")
        data = run_episode(gait=gait, forward_vel=fv, duration_s=8.0)

        tag = f"{gait}_vf{int(fv*10):02d}"
        plot_tracking(data, out_dir / f"tracking_{tag}.png")
        plot_grf(data,      out_dir / f"grf_{tag}.png")
        plot_grf_horizontal(data, out_dir / f"grf_horiz_{tag}.png")

        stats = summary_stats(data)
        all_stats.append(stats)

    # ---- print summary table -------------------------------------------
    print(f"\n{'='*55}")
    print("  Summary Statistics (second half of each episode)")
    print(f"{'='*55}")
    for s in all_stats:
        print(f"\n  Gait: {s['gait'].upper()}")
        for k, v in s.items():
            if k != "gait":
                print(f"    {k:25s}: {v}")

    print(f"\nAll plots saved to: {out_dir.resolve()}")
