# Dasar Inteligensi Artifisial Tugas Besar 2 - Phishing Detection & Football Player Rating

## Deskripsi

Repository **IF3070_G18_emoh** berisi pengerjaan Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial oleh Kelompok 18. Ada dua kasus yang dikerjakan:

1. **Klasifikasi situs phishing**: menebak apakah sebuah situs phishing (`1`) atau sah (`0`) dari fitur URL, isi halaman, dan informasi domain.
2. **Regresi rating pemain sepak bola**: menebak rating overall pemain (47–91) dari atribut teknis, fisik, mental, posisi, dan nilai pasar.

Seluruh kode, analisis, dan penjelasan ada di satu Jupyter Notebook (`src/main.ipynb`) dan disusun mengikuti alur CRISP-DM. Model utama ditulis sendiri (*from scratch*) dengan NumPy, lalu dibandingkan dengan scikit-learn.

## Fitur

- Empat model *from scratch* dengan NumPy:
  - **Decision Tree C4.5**: *gain ratio*, penanganan `NaN`, dan *cost-complexity pruning*
  - **Logistic Regression**: regularisasi L1, L2, dan Elastic Net
  - **Naive Bayes**: fitur diskret, Laplace smoothing, dan log-sum-exp
  - **Linear Regression**: GD, mini-batch, momentum (FISTA), Ridge, Lasso, dan normal equation
- Pembagian train/validation 80:20 tanpa kebocoran data. Semua statistik persiapan data hanya dihitung dari data latih.
- Perbandingan setiap model dengan padanannya di scikit-learn.
- Simpan dan muat model ke `.npz` dan `.json` tanpa `pickle`.
- Error analysis untuk klasifikasi (termasuk perbandingan kesalahan antarmodel) dan regresi.
- Bonus: visualisasi pohon C4.5, *cost-sensitive classification*, dan video kontur log-loss (butuh FFmpeg).
- Hasil yang bisa diulang: seed tetap, dan file submission sama persis setiap kali notebook dijalankan ulang.

## Struktur Repository

```plaintext
IF3070_G18_emoh/
│
├── data/
│   ├── classification/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── sample_submission.csv
│   └── regression/
│       ├── train.csv
│       ├── test.csv
│       └── sample_submission.csv
├── docs/
├── output/
│   ├── klasifikasi/
│   │   ├── submission_klasifikasi.csv
│   │   ├── submission_klasifikasi_c45.csv
│   │   ├── submission_klasifikasi_nb.csv
│   │   └── ... (grafik .png, tabel .csv/.json, model .npz/.json)
│   ├── regresi/
│   │   ├── submission_regresi.csv
│   │   └── ... (grafik .png, tabel .csv/.json, model .npz/.json)
│   └── bonus/
│       ├── a2_c45_tree_top7.png
│       ├── a2_c45_tree_top15.png
│       └── a3_logistic_loss_contour.mp4
├── src/
│   └── main.ipynb
├── requirements.txt
└── README.md
```

- `src/main.ipynb`: notebook utama proyek
- `data/`: dataset kompetisi Kaggle untuk klasifikasi dan regresi
- `output/klasifikasi/submission_klasifikasi.csv`: submission utama klasifikasi (Logistic Regression)
- `output/klasifikasi/submission_klasifikasi_c45.csv`, `submission_klasifikasi_nb.csv`: submission pembanding dari C4.5 dan Naive Bayes
- `output/regresi/submission_regresi.csv`: submission regresi (Linear Regression, Ridge L2 dengan GD + momentum)
- `output/`: semua hasil run notebook (grafik, tabel, model tersimpan). Folder `output/processed/` dibuat saat notebook dijalankan dan tidak ikut di-commit.
- `requirements.txt`: daftar library beserta versinya
- `README.md`: dokumentasi proyek

## Library yang Digunakan di `main.ipynb`

| Kategori | Library | Fungsi / Keterangan |
|---|---|---|
| **Core Data & Scientific** | numpy, pandas | Manipulasi data dan array, serta seluruh perhitungan model *from scratch* |
| **Visualisasi** | matplotlib.pyplot, matplotlib.animation (FFMpegWriter, FuncAnimation), matplotlib.colors, matplotlib.patches | Grafik EDA, evaluasi, visualisasi pohon C4.5, dan video kontur log-loss |
| **Persiapan Data** | sklearn.model_selection (train_test_split, StratifiedKFold), <br>sklearn.preprocessing (StandardScaler, OneHotEncoder), <br>sklearn.impute.SimpleImputer, <br>sklearn.compose.ColumnTransformer, <br>sklearn.pipeline.Pipeline | Split data, cross-validation, standarisasi, encoding, dan imputasi |
| **Seleksi & Reduksi Fitur** | sklearn.feature_selection (f_classif, f_regression, mutual_info_classif, mutual_info_regression), <br>sklearn.decomposition.PCA | Peringkat fitur (ANOVA F-score, Mutual Information) dan PCA |
| **Pembanding scikit-learn** | sklearn.tree.DecisionTreeClassifier, <br>sklearn.linear_model (LogisticRegression, LinearRegression, Ridge, Lasso), <br>sklearn.naive_bayes (CategoricalNB, GaussianNB) | Model pembanding untuk model *from scratch* |
| **Pengecekan Metrik** | sklearn.metrics (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, mean_absolute_error, mean_squared_error, r2_score) | Memastikan fungsi metrik NumPy buatan sendiri sama dengan scikit-learn |
| **Utilities** | os, pathlib, json, random, time, shutil, inspect, itertools, heapq, warnings, <br>IPython.display (Image, Video, display) | Path dan file, seed, pengukuran waktu, menampilkan gambar/video di notebook |

## Cara Menjalankan

1. **Clone repository:**
    ```bash
    git clone https://github.com/buahkol/IF3070_G18_emoh.git
    cd IF3070_G18_emoh
    ```

2. **Pasang dependensi** (dikembangkan dengan Python 3.13):
    ```bash
    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ```
    FFmpeg hanya dibutuhkan untuk bonus video kontur log-loss. Kalau FFmpeg tidak ada, sel bonus itu dilewati dan sel lain tetap berjalan. Contoh pemasangan di Debian/Ubuntu:
    ```bash
    sudo apt install ffmpeg
    ```

3. **Jalankan notebook:**
    ```bash
    jupyter notebook src/main.ipynb
    ```
    Lalu pilih **Kernel → Restart & Run All**. Semua hasil, termasuk file submission, akan ditulis ulang ke folder `output/`.

    Atau jalankan seluruh notebook dari terminal:
    ```bash
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 src/main.ipynb
    ```
    Satu kali run penuh memakan waktu sekitar 7–17 menit, tergantung komputer.

## Kontribusi

| Nama | NIM | Kontribusi |
|---|---|---|
| Nadine Arindy Octavia | 18224012 | Kerangka `main.ipynb`, integrasi seluruh bagian, dan Restart & Run All<br>Kelas dasar `BaseModel` (save dan load), fungsi metrik evaluasi, serta CV dan grid search<br>Split data dan preparation pipeline<br>Data Understanding regresi: kualitas data<br>Evaluasi regresi: metrik dan plot<br>README dan release GitHub |
| Anisa Aulia Alhaqi | 18224080 | Decision Tree Learning from scratch<br>Decision Tree C4.5 with Scikit-Learn<br>Data Understanding klasifikasi: eksplorasi<br>Feature selection dan PCA klasifikasi<br>Improvements klasifikasi: tuning, pruning, dan cross-validation<br>Submission Kaggle klasifikasi<br>Bonus: visualisasi pohon C4.5 top-N cabang |
| Illona Nasywa Hannum | 18224081 | Naive Bayes from scratch<br>Naive Bayes with Scikit-Learn<br>Data Understanding/Data Quality<br>Latar belakang dan kompilasi laporan PDF<br>Cleaning dan scaling/diskretisasi klasifikasi<br>Error analysis klasifikasi |
| Rafael Sean Hadipranoto | 18224100 | Logistic Regression from scratch<br>Logistic Regression with Scikit-Learn<br>Data Understanding regresi: eksplorasi<br>Feature selection dan PCA regresi<br>Model Evaluation klasifikasi<br>Bonus: cost-sensitive classification<br>Bonus: video kontur log-loss<br>Referensi, kontribusi anggota, dan form penggunaan GenAI |
| Riko Satriya Giovanni | 18224108 | Linear Regression from scratch<br>Linear Regression with Scikit-Learn<br>Data Understanding regresi: deskripsi<br>Cleaning, encoding, dan scaling regresi<br>Error analysis regresi<br>Submission Kaggle regresi |

---
