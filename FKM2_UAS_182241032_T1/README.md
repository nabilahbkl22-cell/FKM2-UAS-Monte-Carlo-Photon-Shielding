# FKM2 UAS — Perisai Radiasi 1D dengan Monte Carlo (Tema T1)

**Mahasiswa:** Nabilah Wiedama Putri  
**NIM:** 182241032  
**Topik:** Estimasi peluang transmisi foton pada perisai radiasi 1D.

## Model fisika

Foton datang tegak lurus pada slab homogen dengan tebal `L`. Jarak bebas menuju interaksi mengikuti distribusi eksponensial dengan koefisien atenuasi `MU = 0.132 cm^-1`.

Pada interaksi pertama, foton:
- mengalami hamburan balik dengan peluang `P_H = 0.20`, atau
- diserap dengan peluang `1 - P_H = 0.80`.

Dalam model 1D ini tidak ada kanal hamburan maju. Karena itu, setiap interaksi menghilangkan foton dari berkas transmisi: foton yang terhambur balik keluar melalui sisi masuk, sedangkan foton terserap berhenti di dalam perisai. Transmisi hanya terjadi jika jarak bebas pertama lebih besar atau sama dengan `L`.

Dengan demikian solusi analitiknya adalah `P(L) = exp(-MU * L)`. `P_H` mengatur pembagian kejadian non-transmisi menjadi hamburan balik dan absorpsi, tetapi tidak mengubah probabilitas transmisi. Asumsi ini sengaja dibuat eksplisit agar model dan interpretasi hasil konsisten.

Tebal kritis analitik:
`L* = -ln(P_TARGET) / MU`, sekitar **69.775306 cm** untuk parameter yang ditetapkan.

## Metode numerik

1. **Naive Loop:** satu lintasan Python per foton, sebagai baseline yang mudah diaudit.
2. **Vectorized Analog Monte Carlo:** sampling analog menggunakan NumPy.
3. **Importance Sampling (variance reduction):** sampling jarak bebas dengan koefisien proposal lebih kecil dari `MU`, lalu memberi bobot likelihood ratio `exp(-(MU-MU_PROPOSAL)*x)` pada lintasan yang menembus.

Untuk Importance Sampling, proposal menghasilkan lebih banyak lintasan panjang daripada distribusi fisik. Bobot likelihood ratio mengoreksi perubahan distribusi sehingga estimator tetap tak bias. Estimasi ketidakpastian menggunakan standard error sampel berbobot. Replikasi independen menggunakan child seeds yang diturunkan deterministik dari `SEED=32`.

## Instalasi dan menjalankan

Python 3.10+ direkomendasikan.

```bash
pip install -r requirements.txt
python run_all.py
```

Perintah di atas menjalankan mode `quick` agar pemeriksaan awal selesai relatif cepat. Untuk eksperimen lebih presisi:

```bash
python run_all.py --mode full
```

Pilihan tambahan:

```bash
python run_all.py --mode quick --no-loop
```

`--no-loop` melewati baseline loop lambat, tetapi tetap menjalankan estimator vectorized dan importance sampling.

## Struktur

```text
FKM2_UAS_182241032_T1/
├── README.md
├── requirements.txt
├── run_all.py
├── params.py
├── src/
│   ├── __init__.py
│   ├── solver.py
│   ├── analisis.py
│   └── plot.py
├── data/
└── figures/
```

## Berkas keluaran otomatis

Folder `data/`:
- `analytic_curve.csv` — kurva analitik P(L).
- `grid_estimates.csv` — estimasi transmisi pada grid ketebalan.
- `replications.csv` — hasil replikasi independen pada tebal kritis.
- `convergence.csv` — hasil studi konvergensi terhadap jumlah partikel.
- `critical_thickness.csv` — ringkasan tebal kritis numerik dan analitik.
- `audit_lampiran3.txt` — audit asumsi, estimator, seed, dan konsistensi kode.
- `summary.npz` — array numerik utama untuk pemrosesan ulang.

Folder `figures/`:
- `transmission_vs_thickness.png`
- `critical_thickness.png`
- `convergence_loglog.png`
- `method_comparison.png`

Semua grafik dibuat oleh `src/plot.py` dengan **membaca file dari `data/`**, bukan menghitung ulang simulasi.

## Reproducibility dan batas interpretasi

- Seed utama ditetapkan `SEED=32`; child seeds dibentuk melalui `numpy.random.SeedSequence`.
- Versi dependensi dikunci di `requirements.txt`.
- Hasil dapat direproduksi pada lingkungan dengan versi Python dan pustaka yang sama.
- Estimasi Monte Carlo bersifat stokastik; kesamaan bit-per-bit lintas versi NumPy/perangkat keras tidak dijamin.
- Pada `P_TARGET=1e-4`, simulasi analog membutuhkan jumlah partikel besar agar jumlah transmisi cukup. Importance Sampling disertakan untuk menurunkan varians.
- Model ini adalah model transport 1D minimal. Jika ingin memodelkan hamburan maju, energi foton, geometri 3D, atau hamburan berulang, hukum transport dan solusi analitik harus diperluas.
