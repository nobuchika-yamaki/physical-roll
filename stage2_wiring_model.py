"""Stage 2: Neural wiring-cost model

Implements the geometric axial-twist model described in the manuscript
"Bilateral motor coordination" (wiring-cost asymmetry between ipsi- and
contralateral projections).

Usage (command line):
    python stage2_wiring_model.py
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict


@dataclass
class GeometryParams:
    b: float = 1.0  # half-distance between cortical points (pre-twist)
    d: float = 1.0  # half-distance between motor pools
    h: float = 1.0  # vertical offset of cortical points
    alpha_deg: float = 180.0  # twist angle in degrees


def rotate_points(points: np.ndarray, alpha_rad: float) -> np.ndarray:
    """Rotate 2D points by angle alpha (radians) around the origin."""
    R = np.array([[np.cos(alpha_rad), -np.sin(alpha_rad)],
                  [np.sin(alpha_rad),  np.cos(alpha_rad)]])
    return (R @ points.T).T


def wiring_cost_ratio(params: GeometryParams) -> Dict[str, float]:
    """Compute ipsi and contra wiring cost and their ratio.

    Motor pools:
        L_pool = (-d, 0)
        R_pool = ( d, 0)
    Pre-twist cortical points:
        L_ctx = (-b, h)
        R_ctx = ( b, h)
    """
    b, d, h = params.b, params.d, params.h
    alpha_rad = np.deg2rad(params.alpha_deg)

    # motor pools
    L_pool = np.array([-d, 0.0])
    R_pool = np.array([ d, 0.0])

    # pre-twist cortex
    L_ctx = np.array([-b, h])
    R_ctx = np.array([ b, h])

    ctx_points = np.stack([L_ctx, R_ctx], axis=0)
    ctx_rot = rotate_points(ctx_points, alpha_rad)
    L_ctx_rot, R_ctx_rot = ctx_rot[0], ctx_rot[1]

    def dist(a, b):
        return float(np.linalg.norm(a - b))

    # ipsilateral wiring
    L_ipsi = dist(L_ctx_rot, L_pool) + dist(R_ctx_rot, R_pool)
    # contralateral wiring
    L_contra = dist(L_ctx_rot, R_pool) + dist(R_ctx_rot, L_pool)

    ratio = L_contra / L_ipsi

    return {
        "L_ipsi": L_ipsi,
        "L_contra": L_contra,
        "ratio": ratio,
    }


def sweep_twist_angles(b: float = 1.0,
                       d: float = 1.0,
                       h: float = 1.0,
                       angles_deg=None) -> Dict[str, np.ndarray]:
    """Compute cost ratio across a range of twist angles (degrees)."""
    if angles_deg is None:
        angles_deg = np.arange(120.0, 210.0 + 1e-9, 5.0)

    ratios = []
    L_ipsi_list = []
    L_contra_list = []

    for alpha in angles_deg:
        p = GeometryParams(b=b, d=d, h=h, alpha_deg=alpha)
        res = wiring_cost_ratio(p)
        ratios.append(res["ratio"])
        L_ipsi_list.append(res["L_ipsi"])
        L_contra_list.append(res["L_contra"])

    return {
        "angles_deg": np.array(angles_deg),
        "ratio": np.array(ratios),
        "L_ipsi": np.array(L_ipsi_list),
        "L_contra": np.array(L_contra_list),
    }


def random_geometry_analysis(n_samples: int = 10000,
                             angles_deg=None,
                             rng_seed: int = 0) -> Dict[str, float]:
    """Random-geometry robustness analysis.

    b, d, h ~ Uniform[0.5, 1.5]
    For each sample and each angle, compute ratio and count cases where
    contralateral wiring is shorter than ipsilateral wiring.
    """
    if angles_deg is None:
        angles_deg = np.arange(120.0, 210.0 + 1e-9, 5.0)

    rng = np.random.default_rng(rng_seed)
    angles_deg = np.array(angles_deg)

    n_contra_better = 0
    n_total = 0

    for _ in range(n_samples):
        b = rng.uniform(0.5, 1.5)
        d = rng.uniform(0.5, 1.5)
        h = rng.uniform(0.5, 1.5)
        for alpha in angles_deg:
            p = GeometryParams(b=b, d=d, h=h, alpha_deg=alpha)
            res = wiring_cost_ratio(p)
            if res["L_contra"] < res["L_ipsi"]:
                n_contra_better += 1
            n_total += 1

    frac_contra_shorter = n_contra_better / n_total if n_total > 0 else np.nan

    return {
        "n_samples": n_samples,
        "n_angles": int(len(angles_deg)),
        "n_total_cases": n_total,
        "n_contra_shorter": n_contra_better,
        "fraction_contra_shorter": frac_contra_shorter,
    }


if __name__ == "__main__":
    # Example usage
    base_res = sweep_twist_angles()
    print("=== Twist-angle sweep (b=d=h=1.0) ===")
    print(f"Angles (deg): {base_res['angles_deg']}")
    print(f"Ratio (L_contra / L_ipsi): {base_res['ratio']}")
    print()

    print("=== Random-geometry analysis ===")
    rand_res = random_geometry_analysis(n_samples=1000)
    print(f"Total cases: {rand_res['n_total_cases']}")
    print(f"Contra shorter in: {rand_res['n_contra_shorter']} cases"
          f" ({rand_res['fraction_contra_shorter']*100:.2f}% )")
