"""Seluruh parameter fisika, identitas, dan konfigurasi eksperimen."""

from pathlib import Path
import numpy as np

# Identitas
STUDENT_NAME = "Nabilah Wiedama Putri"
NIM = "182241032"
NIM_LAST_3 = (0, 3, 2)
A, B, C = NIM_LAST_3
AB = 32

# Parameter fisika (satuan panjang cm)
MU = 0.132
LAMBDA = 1.0 / MU
P_H = 0.20
P_ABSORPTION = 1.0 - P_H
P_TARGET = 1.0e-4
SEED = 32

# Proposal importance sampling; harus lebih kecil daripada MU.
MU_PROPOSAL = MU * 0.5

# Grid ketebalan dan titik evaluasi
L_MIN_CM = 45.0
L_MAX_CM = 85.0
N_L_GRID = 21
L_GRID_CM = np.linspace(L_MIN_CM, L_MAX_CM, N_L_GRID)
L_CRITICAL_ANALYTIC_CM = -np.log(P_TARGET) / MU

# Konfigurasi mode. Angka eksperimen dikonsentrasikan di sini.
MODE_CONFIG = {
    "quick": {
        "n_grid": 100_000,
        "n_rep": 4,
        "n_convergence": 4,
        "convergence_counts": (2_000, 10_000, 50_000, 100_000),
        "n_loop": 20_000,
    },
    "full": {
        "n_grid": 1_000_000,
        "n_rep": 8,
        "n_convergence": 5,
        "convergence_counts": (10_000, 50_000, 200_000, 500_000, 1_000_000),
        "n_loop": 100_000,
    },
}

# Direktori proyek
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"
