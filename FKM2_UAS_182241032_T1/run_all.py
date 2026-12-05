"""Pipeline utama: simulasi -> data -> analisis -> grafik."""

import argparse
import csv
import time
from pathlib import Path
import numpy as np

from params import (
    STUDENT_NAME, NIM, MU, P_H, P_TARGET, SEED, L_GRID_CM,
    L_CRITICAL_ANALYTIC_CM, MODE_CONFIG, DATA_DIR, FIGURES_DIR,
)
from src.solver import (
    naive_loop, vectorized_analog, importance_sampling,
    make_child_seeds, analytic_transmission,
)
from src.analisis import (
    summarize_replicates, loglog_regression,
    interpolate_critical_thickness, audit_lampiran3,
)
from src.plot import make_all_plots


def write_csv(path, rows, fieldnames=None):
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    total_start = time.perf_counter()

    parser = argparse.ArgumentParser(description="Simulasi perisai radiasi 1D Monte Carlo")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--no-loop", action="store_true",
                        help="Lewati metode Naive Loop yang lebih lambat.")
    args = parser.parse_args()

    cfg = MODE_CONFIG[args.mode]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 68)
    print("SIMULASI PERISAI RADIASI 1D — MONTE CARLO")
    print(f"Mahasiswa: {STUDENT_NAME} | NIM: {NIM}")
    print(f"Mode={args.mode} | seed utama={SEED} | MU={MU} cm^-1 | P_H={P_H}")
    print(f"Tebal kritis analitik = {L_CRITICAL_ANALYTIC_CM:.6f} cm")
    print("=" * 68)

    # Kurva analitik sebagai referensi.
    analytic_rows = [
        {"L_cm": float(L), "P_analytic": float(analytic_transmission(L))}
        for L in L_GRID_CM
    ]
    write_csv(DATA_DIR / "analytic_curve.csv", analytic_rows)

    # Estimasi grid untuk vectorized analog dan importance sampling.
    grid_rows = []
    seeds = make_child_seeds(SEED, len(L_GRID_CM) * 2)
    seed_i = 0
    for L in L_GRID_CM:
        for method_name, fn in (
            ("vectorized_analog", vectorized_analog),
            ("importance_sampling", importance_sampling),
        ):
            result = fn(float(L), cfg["n_grid"], seeds[seed_i])
            seed_i += 1
            result["P_analytic"] = float(analytic_transmission(L))
            result["absolute_error"] = abs(result["p_hat"] - result["P_analytic"])
            grid_rows.append(result)
    write_csv(DATA_DIR / "grid_estimates.csv", grid_rows)

    # Replikasi independen pada tebal kritis analitik.
    methods = [("vectorized_analog", vectorized_analog),
               ("importance_sampling", importance_sampling)]
    if not args.no_loop:
        methods.insert(0, ("naive_loop", naive_loop))

    total_rep_seeds = len(methods) * cfg["n_rep"]
    rep_seeds = make_child_seeds(SEED + 1, total_rep_seeds)
    rep_rows = []
    cursor = 0
    for method_name, fn in methods:
        for rep in range(1, cfg["n_rep"] + 1):
            n = cfg["n_loop"] if method_name == "naive_loop" else cfg["n_grid"]
            result = fn(L_CRITICAL_ANALYTIC_CM, n, rep_seeds[cursor])
            cursor += 1
            result["replicate"] = rep
            result["P_analytic"] = float(P_TARGET)
            result["absolute_error"] = abs(result["p_hat"] - P_TARGET)
            rep_rows.append(result)
    write_csv(DATA_DIR / "replications.csv", rep_rows)

    # Benchmark waktu komputasi: Naive Loop vs Vectorized Analog.
    benchmark_n = cfg["n_grid"]
    benchmark_rows = []

    for method_name, fn in [
        ("naive_loop", naive_loop),
        ("vectorized_analog", vectorized_analog),
    ]:
        start_time = time.perf_counter()

        result = fn(
            L_CRITICAL_ANALYTIC_CM,
            benchmark_n,
            SEED + 100
        )

        elapsed = time.perf_counter() - start_time

        benchmark_rows.append({
            "method": method_name,
            "N": benchmark_n,
            "runtime_seconds": elapsed,
            "p_hat": result["p_hat"],
        })

        print(
            f"Benchmark {method_name}: "
            f"{elapsed:.6f} detik"
        )

    write_csv(DATA_DIR / "benchmark_runtime.csv", benchmark_rows)
    
    # Studi konvergensi: beberapa replikasi independen untuk setiap N.
    conv_rows = []
    conv_counts = cfg["convergence_counts"]
    n_conv_rep = cfg["n_convergence"]

    conv_methods = (
        ("vectorized_analog", vectorized_analog),
        ("importance_sampling", importance_sampling),
    )

    total_conv_seeds = len(conv_methods) * len(conv_counts) * n_conv_rep
    conv_seeds = make_child_seeds(SEED + 2, total_conv_seeds)
    cursor = 0

    for method_name, fn in conv_methods:
        for n in conv_counts:
            estimates = []

            for rep in range(1, n_conv_rep + 1):
                result = fn(
                    L_CRITICAL_ANALYTIC_CM,
                    n,
                    conv_seeds[cursor]
                )
                cursor += 1
                estimates.append(result["p_hat"])

                conv_rows.append({
                    "method": method_name,
                    "N": int(n),
                    "replicate": rep,
                    "p_hat": result["p_hat"],
                    "se": result["se"],
                    "P_analytic": P_TARGET,
                    "absolute_error": abs(result["p_hat"] - P_TARGET),
                })

            estimates = np.asarray(estimates, dtype=float)
            rmse = float(np.sqrt(np.mean((estimates - P_TARGET) ** 2)))
            mean_se = float(np.mean([
                row["se"] for row in conv_rows
                if row["method"] == method_name and row["N"] == n
            ]))

            for row in conv_rows:
                if row["method"] == method_name and row["N"] == n:
                    row["rmse_across_replicates"] = rmse
                    row["mean_se"] = mean_se

    write_csv(DATA_DIR / "convergence.csv", conv_rows)


    # Ringkasan tebal kritis dari kurva IS; gunakan rata-rata grid.
    is_grid = [r for r in grid_rows if r["method"] == "importance_sampling"]
    is_grid.sort(key=lambda r: r["L_cm"])
    l_numeric = interpolate_critical_thickness(
        [r["L_cm"] for r in is_grid], [r["p_hat"] for r in is_grid]
    )
    critical_rows = [{
        "P_target": P_TARGET,
        "L_analytic_cm": L_CRITICAL_ANALYTIC_CM,
        "L_numeric_is_cm": l_numeric,
        "MU_cm_inv": MU,
        "P_H": P_H,
        "note": "Interpolasi grid IS; gunakan L analitik sebagai nilai acuan."
    }]
    write_csv(DATA_DIR / "critical_thickness.csv", critical_rows)

    # Ringkasan statistik per metode pada tebal kritis.
    summary_rows = []
    for method_name, _ in methods:
        vals = [r["p_hat"] for r in rep_rows if r["method"] == method_name]
        summary = summarize_replicates(vals)
        summary_rows.append({"method": method_name, **summary})
    write_csv(DATA_DIR / "replicate_summary.csv", summary_rows)

    
    regression_rows = []
    for method_name in ("vectorized_analog", "importance_sampling"):
        subset = [
            r for r in conv_rows
            if r["method"] == method_name
        ]

        # Satu titik untuk setiap N, berdasarkan RMSE antar-replikasi.
        unique_rows = {}
        for row in subset:
            unique_rows[row["N"]] = row

        ordered = sorted(unique_rows.values(), key=lambda r: r["N"])

        fit = loglog_regression(
            [r["N"] for r in ordered],
            [r["rmse_across_replicates"] for r in ordered]
        )

        regression_rows.append({"method": method_name, **fit})
    write_csv(DATA_DIR / "convergence_regression.csv", regression_rows)

    (DATA_DIR / "audit_lampiran3.txt").write_text(
        audit_lampiran3(), encoding="utf-8"
    )
    np.savez_compressed(
        DATA_DIR / "summary.npz",
        L_grid=L_GRID_CM,
        P_analytic=analytic_transmission(L_GRID_CM),
        P_target=P_TARGET,
        L_critical_analytic=L_CRITICAL_ANALYTIC_CM,
    )

    # Plotter hanya membaca file CSV/NPZ hasil simulasi.
    make_all_plots(DATA_DIR, FIGURES_DIR)

    print("\nRingkasan replikasi pada L* analitik:")
    for row in summary_rows:
        print(f"  {row['method']}: mean={row['mean']:.6e}, "
              f"SE antar-replikasi={row['se']:.3e}, n_rep={row['n']}")
    print(f"\nL* analitik: {L_CRITICAL_ANALYTIC_CM:.6f} cm")
    print(f"L* interpolasi grid IS: {l_numeric:.6f} cm")
    print(f"Data tersimpan di: {DATA_DIR}")
    print(f"Grafik tersimpan di: {FIGURES_DIR}")

    total_elapsed = time.perf_counter() - total_start

    print(f"Total waktu eksekusi: {total_elapsed:.3f} detik")

    with open(DATA_DIR / "runtime.txt", "w", encoding="utf-8") as f:
        f.write(f"Mode: {args.mode}\n")
        f.write(f"Total waktu eksekusi: {total_elapsed:.3f} detik\n")

if __name__ == "__main__":
    main()
