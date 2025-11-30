"""Stage 1: Hydrodynamic roll-stability model

This script implements the Stage 1 simulations described in the manuscript
"Bilateral motor coordination" (hydrodynamic roll-stability model).

It provides:
  * roll_torque_wave: Gaussian roll perturbation
  * simulate_architecture: simulate ipsilateral / contralateral control
  * sweep_gains: optimize feedback gains for each architecture
  * sensitivity_analysis: coarse robustness check over key parameters

Usage (from command line):
    python stage1_roll_model.py

This will run a default simulation, perform gain sweeps for both
architectures, and print summary metrics.
"""

import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, Tuple
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------

@dataclass
class HydroParams:
    # Physical / model parameters (nondimensionalized)
    I: float = 1.0      # roll moment of inertia
    c: float = 0.04     # damping
    k: float = 0.1      # restoring stiffness

    # Hydrodynamic parameters
    rho: float = 1000.0
    U: float = 0.5
    S: float = 0.01
    l: float = 0.2
    CLalpha: float = 2.0
    CL0: float = 0.0

    # Perturbation (Gaussian torque)
    A: float = 0.5
    mu: float = 0.1
    sigma: float = 0.02


# ---------------------------------------------------------------------
# Roll perturbation torque
# ---------------------------------------------------------------------

def roll_torque_wave(t: float, params: HydroParams) -> float:
    """Gaussian roll perturbation torque tau_wave(t)."""
    A = params.A
    mu = params.mu
    sigma = params.sigma
    return A * np.exp(-((t - mu) ** 2) / (2.0 * sigma ** 2))


# ---------------------------------------------------------------------
# Fin forces and control architectures
# ---------------------------------------------------------------------

def fin_lift(phi: float, params: HydroParams) -> float:
    """Lift on a single fin for angle phi (radians; here treated as small)."""
    return 0.5 * params.rho * (params.U ** 2) * params.S * (params.CL0 + params.CLalpha * phi)


def fin_torque(theta: float, k_f: float, architecture: str, params: HydroParams) -> float:
    """Compute corrective fin torque given current roll angle.

    architecture: 'ipsi' or 'contra'
    """
    if architecture == 'ipsi':
        # ipsilateral: right fin active, left inactive
        u_R = -k_f * theta
        u_L = 0.0
    elif architecture == 'contra':
        # contralateral: left fin active, right inactive
        u_L = -k_f * theta
        u_R = 0.0
    else:
        raise ValueError("architecture must be 'ipsi' or 'contra'")

    L_left = fin_lift(u_L, params)
    L_right = fin_lift(u_R, params)
    tau_fin = params.l * (L_left - L_right)
    return tau_fin


# ---------------------------------------------------------------------
# Roll dynamics
# ---------------------------------------------------------------------

def roll_dynamics(t: float, y: np.ndarray, k_f: float, architecture: str,
                  params: HydroParams) -> np.ndarray:
    """ODE for roll angle (theta) and angular velocity (omega)."""
    theta, omega = y
    tau_wave = roll_torque_wave(t, params)
    tau_fin = fin_torque(theta, k_f, architecture, params)

    dtheta = omega
    domega = (tau_fin - tau_wave - params.c * omega - params.k * theta) / params.I
    return np.array([dtheta, domega])


# ---------------------------------------------------------------------
# Simulation helpers
# ---------------------------------------------------------------------

def simulate_architecture(k_f: float,
                          architecture: str,
                          t_span: Tuple[float, float] = (0.0, 5.0),
                          y0: Tuple[float, float] = (0.0, 0.0),
                          dt: float = 0.001,
                          params: HydroParams = None) -> Dict[str, np.ndarray]:
    """Simulate roll dynamics for a given control architecture and gain.

    Returns a dict with time, theta, omega, tau_wave, tau_fin.
    """
    if params is None:
        params = HydroParams()

    def ode(t, y):
        return roll_dynamics(t, y, k_f=k_f, architecture=architecture, params=params)

    t_eval = np.arange(t_span[0], t_span[1] + dt, dt)
    sol = solve_ivp(ode, t_span, y0, t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10)

    t = sol.t
    theta = sol.y[0]
    omega = sol.y[1]
    tau_w = roll_torque_wave(t, params)
    tau_f = np.array([fin_torque(th, k_f, architecture, params) for th in theta])

    return {
        "t": t,
        "theta": theta,
        "omega": omega,
        "tau_wave": tau_w,
        "tau_fin": tau_f,
        "params": params,
        "architecture": architecture,
        "k_f": k_f,
    }


def compute_cost(sim_result: Dict[str, np.ndarray], weight_effort: float = 0.1) -> Dict[str, float]:
    """Compute performance metrics and cost J for a simulation result."""
    t = sim_result["t"]
    theta = sim_result["theta"]
    tau_f = sim_result["tau_fin"]

    theta_final = float(np.abs(theta[-1]))
    # Actuation effort as integral of squared control
    effort = float(np.trapz(tau_f ** 2, t))
    J = theta_final + weight_effort * effort

    return {
        "theta_final": theta_final,
        "effort": effort,
        "J": J,
    }


# ---------------------------------------------------------------------
# Gain sweep and sensitivity analysis
# ---------------------------------------------------------------------

def sweep_gains(architecture: str,
                k_min: float = 0.1,
                k_max: float = 2.0,
                k_step: float = 0.01,
                dt: float = 0.001,
                params: HydroParams = None) -> Dict[str, np.ndarray]:
    """Sweep over gains and compute cost for each, return optimal gain and metrics."""
    if params is None:
        params = HydroParams()

    gains = np.arange(k_min, k_max + 1e-9, k_step)
    costs = []
    theta_finals = []
    efforts = []

    for k_f in gains:
        sim = simulate_architecture(k_f, architecture, dt=dt, params=params)
        metrics = compute_cost(sim)
        theta_finals.append(metrics["theta_final"]
                            )
        efforts.append(metrics["effort"]
                       )
        costs.append(metrics["J"]
                     )

    gains = np.array(gains)
    costs = np.array(costs)
    theta_finals = np.array(theta_finals)
    efforts = np.array(efforts)

    idx_opt = int(np.argmin(costs))
    k_opt = float(gains[idx_opt])

    return {
        "gains": gains,
        "costs": costs,
        "theta_final": theta_finals,
        "effort": efforts,
        "k_opt": k_opt,
        "J_opt": float(costs[idx_opt]),
        "theta_final_opt": float(theta_finals[idx_opt]),
        "effort_opt": float(efforts[idx_opt]),
    }


def sensitivity_analysis(architecture: str,
                         k_f: float,
                         variations=(0.5, 2.0),
                         params: HydroParams = None) -> Dict[str, Dict[str, float]]:
    """Coarse sensitivity analysis varying I, k, and CLalpha by given factors.

    Returns a dict mapping condition name -> metrics.
    """
    if params is None:
        base = HydroParams()
    else:
        base = params

    results = {}

    def add_result(label, p):
        sim = simulate_architecture(k_f, architecture, params=p)
        metrics = compute_cost(sim)
        results[label] = metrics

    # baseline
    add_result("baseline", base)

    for factor in variations:
        # I
        p_I = HydroParams(**{**base.__dict__, "I": base.I * factor})
        add_result(f"I_x{factor}", p_I)
        # k
        p_k = HydroParams(**{**base.__dict__, "k": base.k * factor})
        add_result(f"k_x{factor}", p_k)
        # CLalpha
        p_cl = HydroParams(**{**base.__dict__, "CLalpha": base.CLalpha * factor})
        add_result(f"CLalpha_x{factor}", p_cl)

    return results


# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------

def _print_summary(label: str, sweep_res: Dict[str, np.ndarray]):
    print(f"=== {label} ===")
    print(f"Optimal gain k_f: {sweep_res['k_opt']:.3f}")
    print(f"  theta_final_opt: {sweep_res['theta_final_opt']:.3e}")
    print(f"  effort_opt:      {sweep_res['effort_opt']:.3e}")
    print(f"  J_opt:           {sweep_res['J_opt']:.3e}")
    print()


if __name__ == "__main__":
    # Default parameter set
    params = HydroParams()

    # Gain sweep for ipsilateral and contralateral
    ipsi_res = sweep_gains("ipsi", params=params)
    contra_res = sweep_gains("contra", params=params)

    _print_summary("Ipsilateral", ipsi_res)
    _print_summary("Contralateral", contra_res)

    # Sensitivity analysis at each optimal gain
    print("Running sensitivity analysis (this may take a little while)...\n")
    sens_ipsi = sensitivity_analysis("ipsi", k_f=ipsi_res["k_opt"], params=params)
    sens_contra = sensitivity_analysis("contra", k_f=contra_res["k_opt"], params=params)

    def best_J(d): 
        return min(v["J"] for v in d.values())

    print(f"Best J across sensitivity (ipsi):   {best_J(sens_ipsi):.3e}")
    print(f"Best J across sensitivity (contra): {best_J(sens_contra):.3e}")
    print("Done.")
