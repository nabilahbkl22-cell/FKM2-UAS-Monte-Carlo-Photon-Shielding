"""Analisis statistik, konvergensi, tebal kritis, dan audit kode."""

import numpy as np
from scipy.stats import linregress
from params import MU, P_TARGET, L_CRITICAL_ANALYTIC_CM, P_H, P_ABSORPTION


def summarize_replicates(values):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
    se = sd / np.sqrt(values.size) if values.size > 1 else float("nan")
    return {"mean": mean, "sd": sd, "se": se, "n": int(values.size)}


def loglog_regression(n_values, errors):
    """Regresi log10(error) terhadap log10(N), mengabaikan error nol/tak valid."""
    n = np.asarray(n_values, dtype=float)
    e = np.asarray(errors, dtype=float)
    mask = np.isfinite(n) & np.isfinite(e) & (n > 0) & (e > 0)
    if np.count_nonzero(mask) < 2:
        return {"slope": float("nan"), "intercept": float("nan"),
                "r_squared": float("nan")}
    fit = linregress(np.log10(n[mask]), np.log10(e[mask]))
    return {"slope": float(fit.slope), "intercept": float(fit.intercept),
            "r_squared": float(fit.rvalue ** 2)}


def interpolate_critical_thickness(L_values, p_values, target=P_TARGET):
    """
    Interpolasi linear pada P(L) terhadap L di sekitar crossing target.
    Mengembalikan NaN bila data tidak mengapit target.
    """
    L = np.asarray(L_values, dtype=float)
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(L)
    L, p = L[order], p[order]
    for i in range(len(L) - 1):
        if (p[i] - target) == 0:
            return float(L[i])
        if (p[i] - target) * (p[i + 1] - target) <= 0:
            if p[i + 1] == p[i]:
                return float((L[i] + L[i + 1]) / 2)
            return float(L[i] + (target - p[i]) *
                         (L[i + 1] - L[i]) / (p[i + 1] - p[i]))
    return float("nan")


def audit_lampiran3():
    """Audit ringkas yang dapat dilampirkan sebagai Lampiran 3 laporan."""
    lines = [
        "AUDIT KODE — LAMPIRAN 3",
        "1. Parameter MU, P_H, P_TARGET, SEED, dan MU_PROPOSAL diambil dari params.py.",
        "2. Seed utama 32 diturunkan menjadi child seeds deterministik via SeedSequence.spawn.",
        "3. Jarak bebas fisik mengikuti distribusi eksponensial dengan mean 1/MU.",
        "4. Transmisi terjadi jika jarak bebas pertama >= L.",
        "5. Pada interaksi, peluang balik=P_H dan peluang absorpsi=1-P_H.",
        "6. Tidak ada hamburan maju dalam model ini; karena itu P(L)=exp(-MU*L).",
        "7. Importance sampling memakai rasio densitas lengkap termasuk faktor MU/MU_PROPOSAL.",
        "8. Standard error analog memakai galat Bernoulli; IS memakai simpangan baku bobot/sqrt(N).",
        "9. Grafik dibuat terpisah oleh plot.py dan hanya membaca file pada folder data/.",
        "10. Reproduksibilitas numerik bergantung pada versi pustaka dan lingkungan eksekusi.",
        f"MU={MU:.12g} cm^-1; P_H={P_H:.12g}; P_absorption={P_ABSORPTION:.12g}.",
        f"P_TARGET={P_TARGET:.12g}; L*_analytic={L_CRITICAL_ANALYTIC_CM:.8f} cm.",
        "Catatan: P_H tidak memengaruhi transmisi pada model 1D tanpa kanal hamburan maju."
    ]
    return "\n".join(lines)


def confidence_interval_95(mean, se):
    """Interval normal aproksimasi 95%."""
    return float(mean - 1.96 * se), float(mean + 1.96 * se)
