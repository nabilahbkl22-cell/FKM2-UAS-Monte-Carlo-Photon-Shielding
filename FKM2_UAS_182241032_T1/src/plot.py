
"""Pembuatan grafik PNG dari hasil simulasi pada folder data/."""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def make_all_plots(data_dir, figures_dir):
    data_dir = Path(data_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    analytic = pd.read_csv(data_dir / "analytic_curve.csv")
    grid = pd.read_csv(data_dir / "grid_estimates.csv")
    reps = pd.read_csv(data_dir / "replications.csv")
    conv = pd.read_csv(data_dir / "convergence.csv")
    critical = pd.read_csv(data_dir / "critical_thickness.csv")

    # 1. Peluang transmisi terhadap tebal perisai
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(
        analytic["L_cm"],
        analytic["P_analytic"],
        label="Analitik"
    )

    for method, group in grid.groupby("method"):
        ax.scatter(
            group["L_cm"],
            group["p_hat"],
            s=24,
            label=method
        )

    ax.axhline(
        float(critical["P_target"].iloc[0]),
        linestyle="--",
        label="P target"
    )

    ax.set(
        xlabel="Tebal perisai, L (cm)",
        ylabel="Peluang transmisi",
        title="Peluang transmisi terhadap tebal perisai"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figures_dir / "transmission_vs_thickness.png",
        dpi=180
    )
    plt.close(fig)

    # 2. Perbandingan tebal kritis
    fig, ax = plt.subplots(figsize=(7, 4.5))

    l_analytic = float(critical["L_analytic_cm"].iloc[0])
    l_numeric = float(critical["L_numeric_is_cm"].iloc[0])

    ax.bar(
        ["Analitik", "Interpolasi IS"],
        [l_analytic, l_numeric]
    )

    ax.set(
        ylabel="Tebal kritis (cm)",
        title="Perbandingan tebal kritis"
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        figures_dir / "critical_thickness.png",
        dpi=180
    )
    plt.close(fig)

    
    
    # 3. Konvergensi berdasarkan RMSE antar-replikasi
    fig, ax = plt.subplots(figsize=(7, 5))

    for method in ["vectorized_analog", "importance_sampling"]:
        group = conv[conv["method"] == method].copy()

        group["N"] = pd.to_numeric(group["N"], errors="coerce")
        group["rmse_across_replicates"] = pd.to_numeric(
            group["rmse_across_replicates"], errors="coerce"
        )

        grouped = (
            group.groupby("N")["rmse_across_replicates"]
            .mean()
            .reset_index()
            .sort_values("N")
        )

        grouped = grouped[
            grouped["N"].notna()
            & grouped["rmse_across_replicates"].notna()
            & (grouped["rmse_across_replicates"] > 0)
        ]

        ax.scatter(
            grouped["N"],
            grouped["rmse_across_replicates"],
            s=65,
            label=method
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(
        xlabel="Jumlah partikel, N",
        ylabel="RMSE antar-replikasi",
        title="Konvergensi RMSE Monte Carlo"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "convergence_loglog.png", dpi=180)
    plt.close(fig)

    # 4. Perbandingan estimator pada tebal kritis
    fig, ax = plt.subplots(figsize=(7, 5))

    for method, group in reps.groupby("method"):
        ax.errorbar(
            group["replicate"],
            group["p_hat"],
            yerr=1.96 * group["se"],
            marker="o",
            linestyle="none",
            capsize=3,
            label=method
        )

    target = float(critical["P_target"].iloc[0])
    ax.axhline(
        target,
        linestyle="--",
        label="Target"
    )

    ax.set(
        xlabel="Indeks replikasi",
        ylabel="Estimasi P(L*)",
        title="Perbandingan estimator pada tebal kritis"
    )

    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        figures_dir / "method_comparison.png",
        dpi=180
    )
    plt.close(fig)

    print("Semua grafik berhasil dibuat.")
