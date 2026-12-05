import time
import csv
from pathlib import Path

from params import MU, P_TARGET, SEED, DATA_DIR
from src.solver import naive_loop

# Eksperimen E1
N_PARTICLES = 1_000_000_000
L_CRITICAL = -__import__("math").log(P_TARGET) / MU

# Estimasi berdasarkan benchmark 100.000 partikel
BENCHMARK_N = 100_000
BENCHMARK_TIME = 0.106889
estimated_time = (N_PARTICLES / BENCHMARK_N) * BENCHMARK_TIME

print("EKSPERIMEN E1")
print(f"Jumlah partikel : {N_PARTICLES:,}")
print(f"Ketebalan       : {L_CRITICAL:.6f} cm")
print(f"Estimasi waktu  : {estimated_time / 60:.2f} menit")

print("\nSimulasi E1 dimulai...")
start_time = time.perf_counter()

result = naive_loop(
    L_CRITICAL,
    N_PARTICLES,
    SEED + 500
)

actual_time = time.perf_counter() - start_time

print("\nHASIL EKSPERIMEN E1")
print(f"Estimasi waktu : {estimated_time / 60:.2f} menit")
print(f"Waktu aktual   : {actual_time / 60:.2f} menit")
print(f"Probabilitas   : {result['p_hat']:.8e}")
print(f"Standard error : {result['se']:.8e}")

DATA_DIR.mkdir(parents=True, exist_ok=True)

with open(DATA_DIR / "e1_result.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["N", "L_cm", "p_hat", "se", "estimated_seconds", "actual_seconds"])
    writer.writerow([
        N_PARTICLES,
        L_CRITICAL,
        result["p_hat"],
        result["se"],
        estimated_time,
        actual_time
    ])