"""Solver Monte Carlo untuk slab 1D."""

import numpy as np
from params import MU, P_H, P_ABSORPTION, MU_PROPOSAL


def _classify_nontransmitted(rng, n):
    """Klasifikasikan lintasan yang berinteraksi: balik atau terserap."""
    backscatter = rng.random(n) < P_H
    return int(np.count_nonzero(backscatter)), int(n - np.count_nonzero(backscatter))


def naive_loop(L_cm, n_particles, seed):
    """Monte Carlo analog dengan loop Python eksplisit per foton."""
    rng = np.random.default_rng(seed)
    transmitted = 0
    backscattered = 0
    absorbed = 0

    for _ in range(int(n_particles)):
        free_path = rng.exponential(1.0 / MU)
        if free_path >= L_cm:
            transmitted += 1
        else:
            if rng.random() < P_H:
                backscattered += 1
            else:
                absorbed += 1

    p_hat = transmitted / n_particles
    se = np.sqrt(p_hat * (1.0 - p_hat) / n_particles)
    return {
        "method": "naive_loop", "L_cm": float(L_cm),
        "n_particles": int(n_particles), "transmitted": transmitted,
        "backscattered": backscattered, "absorbed": absorbed,
        "p_hat": p_hat, "se": se,
    }


def vectorized_analog(L_cm, n_particles, seed):
    """Monte Carlo analog tervektorisasi; setiap foton disampling independen."""
    rng = np.random.default_rng(seed)
    free_paths = rng.exponential(1.0 / MU, size=int(n_particles))
    transmitted_mask = free_paths >= L_cm
    n_transmitted = int(np.count_nonzero(transmitted_mask))
    n_interactions = int(n_particles - n_transmitted)
    n_back, n_abs = _classify_nontransmitted(rng, n_interactions)

    p_hat = n_transmitted / n_particles
    se = np.sqrt(p_hat * (1.0 - p_hat) / n_particles)
    return {
        "method": "vectorized_analog", "L_cm": float(L_cm),
        "n_particles": int(n_particles), "transmitted": n_transmitted,
        "backscattered": n_back, "absorbed": n_abs,
        "p_hat": p_hat, "se": se,
    }


def importance_sampling(L_cm, n_particles, seed):
    """
    Importance sampling untuk kejadian X >= L.

    Proposal X~Exp(MU_PROPOSAL). Untuk lintasan yang lolos, likelihood
    ratio f_MU(x)/f_proposal(x) = (MU/MU_PROPOSAL)
    * exp(-(MU-MU_PROPOSAL)*x). Karena event dinilai dari densitas
    kontinu, faktor prefaktor MU/MU_PROPOSAL wajib disertakan.
    """
    rng = np.random.default_rng(seed)
    x = rng.exponential(1.0 / MU_PROPOSAL, size=int(n_particles))
    weights = np.zeros(int(n_particles), dtype=float)
    mask = x >= L_cm
    weights[mask] = (
        (MU / MU_PROPOSAL)
        * np.exp(-(MU - MU_PROPOSAL) * x[mask])
    )

    p_hat = float(np.mean(weights))
    se = float(np.std(weights, ddof=1) / np.sqrt(n_particles))
    return {
        "method": "importance_sampling", "L_cm": float(L_cm),
        "n_particles": int(n_particles), "transmitted": int(mask.sum()),
        "backscattered": 0, "absorbed": 0,
        "p_hat": p_hat, "se": se,
        "proposal_transmission_fraction": float(mask.mean()),
    }


def make_child_seeds(seed, n):
    """Child seeds independen dan deterministik dari satu seed utama."""
    sequence = np.random.SeedSequence(int(seed))
    children = sequence.spawn(int(n))
    return [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]


def analytic_transmission(L_cm):
    """Solusi analitik model 1D."""
    return np.exp(-MU * np.asarray(L_cm, dtype=float))
