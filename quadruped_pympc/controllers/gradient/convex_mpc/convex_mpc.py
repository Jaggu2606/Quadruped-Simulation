"""Convex MPC controller for quadruped locomotion.

Implements the single rigid body dynamics (SRBD) convex MPC formulation
from: Di Carlo et al., "Dynamic Locomotion in the MIT Cheetah 3 Through
Convex Model-Predictive Control", IROS 2018.
https://dspace.mit.edu/bitstream/handle/1721.1/138000/convex_mpc_2fix.pdf

State vector (13):  [p(3), v(3), Θ(3), ω(3), g(1)]
  p  – CoM position in world frame
  v  – CoM linear velocity in world frame
  Θ  – ZYX Euler angles (roll, pitch, yaw)
  ω  – angular velocity in world frame
  g  – gravitational acceleration constant (appended for affine dynamics)

Input vector (12):  [f_FL(3), f_FR(3), f_RL(3), f_RR(3)]
  Ground-reaction forces at each foot in world frame.
  Swing feet are enforced to zero via variable bounds, keeping the
  OSQP problem structure fixed across timesteps.
"""
import copy

import numpy as np
import scipy.linalg
import osqp
from scipy.sparse import csc_matrix

import quadruped_pympc.config as config


class ConvexMPC:
    """Convex MPC based on Single Rigid Body Dynamics (SRBD).

    The QP minimises:
        sum_{k=0}^{N-1} [ (x_k - x_d_k)^T Q (x_k - x_d_k) + u_k^T R u_k ]
        + (x_N - x_d_N)^T P (x_N - x_d_N)

    subject to:
        x_{k+1} = A_d x_k + B_d_k u_k          (discretised SRBD)
        A_fric u  <=  b_fric                     (linearised friction cone, fixed size)
        lb <= u <= ub                             (swing forces zeroed via bounds)

    The constraint matrix A_fric is kept at constant size (6×4 per step × N steps)
    regardless of the contact pattern, so OSQP can warm-start across timesteps.
    Swing forces are suppressed by setting lb = ub = 0 on those variables.
    """

    # ------------------------------------------------------------------ #
    #  Construction                                                        #
    # ------------------------------------------------------------------ #

    def __init__(self):
        self.horizon = config.mpc_params["horizon"]
        self.dt = config.mpc_params["dt"]
        self.mu = config.mpc_params["mu"]
        self.f_max = config.mpc_params["grf_max"]
        self.f_min = config.mpc_params["grf_min"]
        self.mass = config.mass
        self.gravity = config.gravity_constant
        self.n_feet = 4                 # FL, FR, RL, RR
        self.n_states = 13              # SRBD state dimension
        self.n_u = 3 * 4               # forces per timestep (always 12)

        # ---- Cost weights -----------------------------------------------
        # State: [pos(3), vel(3), euler(3), omega(3), g(1)]
        Q_pos   = np.array([0.0,   0.0,   1500.0])
        Q_vel   = np.array([200.0, 200.0,  200.0])
        Q_euler = np.array([500.0, 500.0,    0.0])
        Q_omega = np.array([ 20.0,  20.0,   50.0])
        Q_g     = np.array([0.0])
        self.Q  = np.diag(np.concatenate([Q_pos, Q_vel, Q_euler, Q_omega, Q_g]))
        self.P  = copy.deepcopy(self.Q)   # terminal cost

        # Input: force regularisation
        self.R = 1e-4 * np.eye(self.n_u)

        # ---- Solver state ------------------------------------------------
        self._prev_forces = np.zeros(self.n_u * self.horizon)

    # ------------------------------------------------------------------ #
    #  Single rigid body dynamics matrices                                 #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _hat(v):
        """Skew-symmetric matrix (cross-product operator) for vector v."""
        return np.array([
            [    0, -v[2],  v[1]],
            [ v[2],     0, -v[0]],
            [-v[1],  v[0],     0],
        ])

    def _get_A_continuous(self, yaw: float) -> np.ndarray:
        """Continuous-time A matrix for SRBD (Eq. 2–5 of MIT MPC paper).

        State order: [p, v, Θ, ω, g]
        ṗ = v
        Θ̇ = R_psi(ψ) ω   (yaw-linearised)
        v̇ = (forces via B) + g_state * [0,0,1]
        ω̇ = (torques via B)
        ġ = 0
        """
        c, s = np.cos(yaw), np.sin(yaw)
        R_psi = np.array([[ c,  s, 0],
                          [-s,  c, 0],
                          [ 0,  0, 1]])
        n = self.n_states
        A = np.zeros((n, n))
        A[0:3, 3:6]   = np.eye(3)    # ṗ = v
        A[6:9, 9:12]  = R_psi        # Θ̇ = R_psi ω
        A[5,   12]    = 1.0          # v̇_z += g_state  (g_state = -9.81)
        return A

    def _get_B_continuous(
        self,
        com_pos: np.ndarray,
        foot_positions: np.ndarray,
        contact: np.ndarray,
        I_world: np.ndarray,
    ) -> np.ndarray:
        """Continuous-time B matrix (13×12, time-varying).

        Columns for swing feet are zeroed so B stays 13×12 regardless
        of contact pattern (keeps OSQP structure stable).
        """
        I_inv = np.linalg.inv(I_world)
        B = np.zeros((self.n_states, self.n_u))
        for i in range(self.n_feet):
            col = 3 * i
            if contact[i]:
                r     = foot_positions[i] - com_pos
                r_hat = self._hat(r)
                B[3:6,  col:col+3] = np.eye(3) / self.mass
                B[9:12, col:col+3] = I_inv @ r_hat
        return B

    def _discretise(self, A_c: np.ndarray, B_c: np.ndarray):
        """Zero-order hold discretisation via matrix exponential."""
        n, m = A_c.shape[0], B_c.shape[1]
        Z          = np.zeros((n + m, n + m))
        Z[:n, :n]  = A_c
        Z[:n, n:]  = B_c
        eZ         = scipy.linalg.expm(Z * self.dt)
        return eZ[:n, :n], eZ[:n, n:]

    # ------------------------------------------------------------------ #
    #  QP formulation (condensed / single-shooting)                       #
    # ------------------------------------------------------------------ #

    def _build_qp(
        self,
        x0: np.ndarray,
        x_ref: np.ndarray,
        A_d: np.ndarray,
        B_d_seq: list,
        contact_sequence: np.ndarray,
    ):
        """Build condensed QP matrices with **fixed** constraint structure.

        Decision variable: U = [u_0^T, …, u_{N-1}^T]  shape (12N,)

        QP:
            min   0.5 U^T H U + f^T U
            s.t.  l_total <= [A_fric; I] U <= u_total

        The friction cone block A_fric is always 6×4×N rows (all feet, all steps),
        so the OSQP problem structure never changes. Swing feet have f=0 via bounds.

        Returns:
            H        (12N, 12N)  positive-definite cost Hessian
            f_vec    (12N,)      linear cost vector
            A_fric   (24N, 12N)  fixed friction cone constraint matrix
            l_fric   (24N,)      lower bounds on A_fric U
            u_fric   (24N,)      upper bounds on A_fric U
            lb       (12N,)      variable lower bounds
            ub       (12N,)      variable upper bounds
        """
        N  = self.horizon
        nx = self.n_states
        nu = self.n_u   # 12

        # ---- Propagation matrices ----------------------------------------
        Phi   = np.zeros((N * nx, nx))
        Gamma = np.zeros((N * nx, N * nu))

        A_pow = np.eye(nx)
        for k in range(N):
            A_pow = A_d @ A_pow
            Phi[k*nx:(k+1)*nx, :] = A_pow
            for j in range(k + 1):
                A_exp = np.linalg.matrix_power(A_d, k - j)
                Gamma[k*nx:(k+1)*nx, j*nu:(j+1)*nu] = A_exp @ B_d_seq[j]

        # ---- Cost -----------------------------------------------------------
        Q_bar = scipy.linalg.block_diag(*([self.Q] * (N - 1) + [self.P]))
        R_bar = scipy.linalg.block_diag(*([self.R] * N))

        X_ref_vec = x_ref[1:].reshape(-1)
        X_pred0   = Phi @ x0

        H     = 2.0 * (R_bar + Gamma.T @ Q_bar @ Gamma)
        f_vec = 2.0 * Gamma.T @ Q_bar @ (X_pred0 - X_ref_vec)

        # ---- Friction cone (fixed size: 6 rows × 4 feet × N steps) ---------
        # For each foot:
        #   [-1, 0, -μ] f ≤ 0   (|fx| ≤ μ fz  →  fx ≤ μ fz)
        #   [ 1, 0, -μ] f ≤ 0
        #   [ 0,-1, -μ] f ≤ 0
        #   [ 0, 1, -μ] f ≤ 0
        #   [ 0, 0, -1 ] f ≤ -f_min   (fz ≥ f_min ↔ -fz ≤ -f_min)
        #   [ 0, 0,  1 ] f ≤  f_max
        mu     = self.mu
        A1f    = np.array([[-1,  0, -mu],
                           [ 1,  0, -mu],
                           [ 0, -1, -mu],
                           [ 0,  1, -mu],
                           [ 0,  0, -1 ],
                           [ 0,  0,  1 ]])
        # Block-diagonal across 4 feet: (24, 12) per timestep
        A_step = scipy.linalg.block_diag(A1f, A1f, A1f, A1f)  # (24, 12)

        n_fric_rows = 24 * N
        A_fric = np.zeros((n_fric_rows, N * nu))
        for k in range(N):
            A_fric[k*24:(k+1)*24, k*nu:(k+1)*nu] = A_step

        # Upper bounds for friction constraints:
        # Rows 0-3 (|f_x|, |f_y|): ≤ 0  (active for stance; swing→0 anyway)
        # Row 4 (-fz):              ≤ -f_min  (fz ≥ f_min)
        # Row 5 (fz):               ≤  f_max
        u_fric_1foot = np.array([0.0, 0.0, 0.0, 0.0, -self.f_min, self.f_max])
        l_fric_1foot = np.full(6, -np.inf)

        u_fric = np.tile(u_fric_1foot, 4 * N)
        l_fric = np.tile(l_fric_1foot, 4 * N)

        # ---- Variable bounds (swing feet → f = 0) -------------------------
        lb = np.full(N * nu, -np.inf)
        ub = np.full(N * nu,  np.inf)

        for k in range(N):
            for i in range(self.n_feet):
                if not contact_sequence[i, k]:
                    s = k * nu + 3 * i
                    lb[s:s+3] = 0.0
                    ub[s:s+3] = 0.0
                else:
                    # Stance: normal force must be non-negative (redundant with
                    # friction row 4, but helps OSQP converge faster)
                    s = k * nu + 3 * i + 2   # z-component
                    lb[s] = self.f_min
                    ub[s] = self.f_max

        return H, f_vec, A_fric, l_fric, u_fric, lb, ub

    # ------------------------------------------------------------------ #
    #  OSQP solve                                                          #
    # ------------------------------------------------------------------ #

    def _solve_osqp(
        self,
        H: np.ndarray,
        f_vec: np.ndarray,
        A_fric: np.ndarray,
        l_fric: np.ndarray,
        u_fric: np.ndarray,
        lb: np.ndarray,
        ub: np.ndarray,
    ):
        """Solve QP via OSQP.

        OSQP form:
            min  0.5 x^T P x + q^T x
            s.t. l <= A x <= u

        We re-setup every call because the sparsity pattern of H changes as
        different feet enter/leave stance (different B columns become active).
        The warm start is provided via OSQP's warm_start() after setup.
        """
        n = H.shape[0]
        A_total = np.vstack([A_fric, np.eye(n)])
        l_total = np.concatenate([l_fric, lb])
        u_total = np.concatenate([u_fric, ub])

        P_sp = csc_matrix(H)
        A_sp = csc_matrix(A_total)

        settings = dict(eps_abs=1e-4, eps_rel=1e-4,
                        max_iter=4000, warm_starting=True, verbose=False, polish=False)

        solver = osqp.OSQP()
        solver.setup(P_sp, f_vec, A_sp, l_total, u_total, **settings)
        solver.warm_start(x=self._prev_forces)

        res    = solver.solve()
        solved = res.info.status in ("solved", "solved_inaccurate")
        u_opt  = res.x if (solved and res.x is not None) else self._prev_forces.copy()
        self._prev_forces = u_opt.copy()
        return u_opt, 0 if solved else 1

    # ------------------------------------------------------------------ #
    #  Public interface (matches Acados_NMPC_Nominal)                      #
    # ------------------------------------------------------------------ #

    def compute_control(
        self,
        state: dict,
        reference: dict,
        contact_sequence: np.ndarray,
        constraint=None,
        external_wrenches: np.ndarray = None,
        inertia: np.ndarray = None,
        mass: float = None,
    ):
        """Compute optimal ground-reaction forces.

        Args:
            state:            dict – 'position', 'linear_velocity',
                              'orientation' (roll,pitch,yaw), 'angular_velocity',
                              'foot_FL','foot_FR','foot_RL','foot_RR'
            reference:        dict – 'ref_position','ref_linear_velocity',
                              'ref_orientation','ref_angular_velocity',
                              'ref_foot_FL','ref_foot_FR','ref_foot_RL','ref_foot_RR'
            contact_sequence: (4, N) binary contact flags [FL,FR,RL,RR]
            inertia:          (9,) flattened inertia tensor (row-major)
            mass:             robot total mass [kg]

        Returns:
            nmpc_GRFs            (12,) forces [FL,FR,RL,RR]
            nmpc_footholds       list of 4 arrays (3,)
            nmpc_predicted_state (12,) next predicted state (pos,vel,euler,omega)
            status               0=ok, 1=failed
        """
        if external_wrenches is None:
            external_wrenches = np.zeros(6)
        if inertia is None:
            inertia = config.inertia.reshape(9)
        if mass is None:
            mass = config.mass
        self.mass = mass

        # ---- Current state -----------------------------------------------
        pos   = np.asarray(state["position"],         dtype=float)
        vel   = np.asarray(state["linear_velocity"],  dtype=float)
        euler = np.asarray(state["orientation"],       dtype=float)
        omega = np.asarray(state["angular_velocity"], dtype=float)
        foot_pos = np.array([state["foot_FL"], state["foot_FR"],
                             state["foot_RL"], state["foot_RR"]], dtype=float)

        g_state = -self.gravity           # MIT convention: -9.81
        x0 = np.concatenate([pos, vel, euler, omega, [g_state]])

        # ---- Inertia in world frame --------------------------------------
        I_body  = np.asarray(inertia, dtype=float).reshape(3, 3)
        yaw     = euler[2]
        Rz      = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                             [np.sin(yaw),  np.cos(yaw), 0],
                             [0,            0,           1]])
        I_world = Rz @ I_body @ Rz.T

        # ---- Reference trajectory ----------------------------------------
        x_des = np.concatenate([
            np.asarray(reference["ref_position"],        dtype=float),
            np.asarray(reference["ref_linear_velocity"], dtype=float),
            np.asarray(reference["ref_orientation"],     dtype=float),
            np.asarray(reference["ref_angular_velocity"],dtype=float),
            [g_state],
        ])
        N     = self.horizon
        x_ref = np.tile(x_des, (N + 1, 1))
        x_ref[0] = x0

        # ---- Dynamics matrices ------------------------------------------
        A_c  = self._get_A_continuous(yaw)
        A_d, _ = self._discretise(A_c, np.zeros((self.n_states, self.n_u)))

        B_d_seq = []
        for k in range(N):
            contact_k = contact_sequence[:, k].astype(bool)
            B_c_k     = self._get_B_continuous(pos, foot_pos, contact_k, I_world)
            _, B_d_k  = self._discretise(A_c, B_c_k)
            B_d_seq.append(B_d_k)

        # ---- Build & solve QP --------------------------------------------
        H, f_vec, A_fric, l_fric, u_fric, lb, ub = self._build_qp(
            x0, x_ref, A_d, B_d_seq, contact_sequence[:, :N]
        )
        u_opt, status = self._solve_osqp(H, f_vec, A_fric, l_fric, u_fric, lb, ub)

        # ---- Extract first-step GRFs ------------------------------------
        nmpc_GRFs    = u_opt[:12].copy()
        contact_now  = contact_sequence[:, 0].astype(bool)
        for i in range(self.n_feet):
            if not contact_now[i]:
                nmpc_GRFs[3*i:3*i+3] = 0.0

        # ---- Predicted next state ----------------------------------------
        B_d0              = B_d_seq[0]
        x_next            = A_d @ x0 + B_d0 @ nmpc_GRFs
        nmpc_predicted_state = x_next[:12]

        # ---- Footholds: pass through reference ---------------------------
        nmpc_footholds = [
            reference["ref_foot_FL"][0],
            reference["ref_foot_FR"][0],
            reference["ref_foot_RL"][0],
            reference["ref_foot_RR"][0],
        ]

        return nmpc_GRFs, nmpc_footholds, nmpc_predicted_state, status

    def reset(self):
        """Reset warm-start between episodes."""
        self._prev_forces = np.zeros(self.n_u * self.horizon)
