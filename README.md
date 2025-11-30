# Bilateral Motor Coordination – Simulation Code

This repository contains Python code for the two-stage model described in the
manuscript *"Bilateral motor coordination"*:

- `stage1_roll_model.py`: hydrodynamic roll-stability model (Stage 1)
- `stage2_wiring_model.py`: neural wiring-cost model based on axial twist (Stage 2)
- `run_all.py`: convenience script that runs both stages and prints summary metrics.

## Requirements

- Python 3.10+
- NumPy
- SciPy

You can install the dependencies via:

```bash
pip install -r requirements.txt
```

## Usage

Run Stage 1 only:

```bash
python stage1_roll_model.py
```

Run Stage 2 only:

```bash
python stage2_wiring_model.py
```

Run both stages and print summary metrics:

```bash
python run_all.py
```

All parameters are defined at the top of each script and can be modified
directly for exploratory analyses.
