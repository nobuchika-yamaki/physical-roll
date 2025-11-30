"""run_all.py

Convenience script to run both Stage 1 and Stage 2 analyses.
"""

from stage1_roll_model import sweep_gains, sensitivity_analysis, HydroParams
from stage2_wiring_model import sweep_twist_angles, random_geometry_analysis


def main():
    print("=== Stage 1: Hydrodynamic roll-stability model ===\n")
    params = HydroParams()
    ipsi_res = sweep_gains("ipsi", params=params)
    contra_res = sweep_gains("contra", params=params)

    def print_summary(label, res):
        print(f"[{label}]")
        print(f"  k_opt:           {res['k_opt']:.3f}")
        print(f"  theta_final_opt: {res['theta_final_opt']:.3e}")
        print(f"  effort_opt:      {res['effort_opt']:.3e}")
        print(f"  J_opt:           {res['J_opt']:.3e}\n")

    print_summary("Ipsilateral", ipsi_res)
    print_summary("Contralateral", contra_res)

    print("Running sensitivity analysis (1000x1000 grid approx.)...\n")
    sens_ipsi = sensitivity_analysis("ipsi", k_f=ipsi_res["k_opt"], params=params)
    sens_contra = sensitivity_analysis("contra", k_f=contra_res["k_opt"], params=params)

    def best_J(d):
        return min(v["J"] for v in d.values())

    print(f"Best J across sensitivity (ipsi):   {best_J(sens_ipsi):.3e}")
    print(f"Best J across sensitivity (contra): {best_J(sens_contra):.3e}\n")

    print("=== Stage 2: Wiring-cost model ===\n")
    twist_res = sweep_twist_angles()
    print(f"Angles (deg): {twist_res['angles_deg']}")
    print(f"Ratio (L_contra / L_ipsi): {twist_res['ratio']}\n")

    rand_res = random_geometry_analysis(n_samples=1000)
    print("Random-geometry analysis (1000 samples):")
    print(f"  Contra shorter in {rand_res['n_contra_shorter']} / {rand_res['n_total_cases']} cases"
          f" ({rand_res['fraction_contra_shorter']*100:.2f}% )\n")


if __name__ == "__main__":
    main()
