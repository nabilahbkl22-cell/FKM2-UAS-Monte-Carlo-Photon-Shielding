import numpy as np

# transmisi()
def transmisi(L, mu, p_h, N, seed=None):
    """Perkiraan fraksi foton yang tembus slab setebal L."""
    np.random.seed(seed)
    lolos = 0

    for k in range(N):
        x = 0.0
        arah = 1

        while True:
            x += arah * np.random.exponential(1.0 / mu)

            if x > L:
                lolos += 1
                break

            if x < 0:
                break

            if np.random.rand() < p_h:
                arah = -arah
            else:
                break

    return lolos / N

# bandingkan_jangkar()

def bandingkan_jangkar(L, mu, p_h, N):
    if p_h != 0:
        raise ValueError(
            "Pembanding exp(-mu*L) hanya valid untuk p_h = 0."
        )

    hasil = transmisi(L, mu, p_h, N, seed=7)
    teori = np.exp(-mu * L)
    galat = abs(hasil - teori) / teori

    return hasil, teori, galat

# Menghitung rata-rata dan simpangan baku dari replikasi independen
def galat_rata_rata(L, mu, p_h, N, K):
    nilai = np.array([
        transmisi(L, mu, p_h, N, seed=7+k)
        for k in range(K)
    ])
    return nilai.mean(), nilai.std(ddof=1)


# Uji pembanding analitik hanya untuk p_h = 0
hasil, teori, galat = bandingkan_jangkar(
    L=69.7753058483,
    mu=0.132,
    p_h=0.0,
    N=1000000
)

print("=== UJI PEMBANDING ANALITIK ===")
print("Hasil simulasi:", hasil)
print("Nilai teori:", teori)
print("Galat relatif:", galat)


# Uji replikasi independen untuk p_h = 0.2
rata_rata, simpangan = galat_rata_rata(
    L=69.7753058483,
    mu=0.132,
    p_h=0.2,
    N=1000000,
    K=5
)

print("\n=== UJI REPLIKASI INDEPENDEN ===")
print("Rata-rata replikasi:", rata_rata)
print("Simpangan baku sampel:", simpangan)
