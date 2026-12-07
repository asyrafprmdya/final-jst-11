# Deteksi Dini Risiko Putus Studi Mahasiswa dengan Backpropagation

Repositori ini berisi kode eksperimen dan dokumentasi penelitian mengenai prediksi serta pemeringkatan risiko putus studi (*dropout*) mahasiswa menggunakan **Jaringan Saraf Tiruan (JST) Feedforward** satu lapisan tersembunyi dengan algoritma **Backpropagation** pada data yang tidak seimbang.

## Overview Project

Dosen wali punya waktu dan kapasitas bimbingan yang terbatas, jadi sekadar tahu label "Dropout" atau "Lulus" saja belum cukup. Proyek ini mengurutkan probabilitas kelas `Dropout` dari lapisan *Softmax* sebagai skor risiko untuk menghasilkan **daftar prioritas mahasiswa** yang paling butuh intervensi bimbingan sejak dini (akhir semester kedua).

Hal utama yang ditekankan dalam eksperimen ini:
- **Anti *Data Leakage*:** Data dibagi secara *stratified* (80:20) terlebih dahulu sebelum prapemrosesan (*scaling* dan *encoding*) maupun *resampling* dilakukan.
- **Evaluasi Berbasis Kapasitas:** Selain metrik global (`Accuracy`, `Macro-F1`, `F1 Dropout`), performa diukur dengan `Precision@k` dan `Recall@k` pada kuota bimbingan $k = 5\%, 10\%, 20\%, 30\%$ dari data uji.
- **Perbandingan Adil:** JST Backpropagation dibandingkan dengan 6 model *baseline* pada skenario data asli, seimbang (*SMOTENC*), pembobotan kelas (*class weight*), serta uji tambahan *undersampling* seimbang.

## Dataset

Penelitian ini menggunakan dataset **Predict Students' Dropout and Academic Success** (Instituto Politécnico de Portalegre) dari UCI Machine Learning Repository:

- **Link Dataset:** [UCI ML Repository - Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- **Ukuran Data:** 4.424 mahasiswa, 36 atribut prediktor (tanpa *missing values*), dan 1 variabel target.
- **Distribusi Kelas Target:**
  - `Graduate`: 2.209 mahasiswa (49,9%)
  - `Dropout`: 1.421 mahasiswa (32,1%)
  - `Enrolled`: 794 mahasiswa (17,9%)
- **Format File:** Simpan file dataset sebagai `data.csv` (pemisah titik koma `;`, encoding `utf-8-sig`) di direktori kerja atau Google Drive.

## Metodologi & Model

1. **Pembagian Data:** Stratified split 80% data latih (3.539) dan 20% data uji (885).
2. **Prapemrosesan (`ColumnTransformer`):**
   - 18 atribut numerik + 1 ordinal: Standardisasi *z-score* (`StandardScaler`).
   - 9 atribut nominal multikategori: *One-Hot Encoding*.
   - 8 atribut biner: Dipertahankan `0/1`.
3. **Penanganan Ketidakseimbangan Kelas (Data Latih):**
   - Data Asli (tanpa *resampling*).
   - **SMOTENC** (1:1:1 menjadi 5.301 sampel latih).
   - **Class Weighting** (penalti *loss* berbanding terbalik dengan frekuensi kelas).
   - **SMOTE-ENN** (khusus *baseline* MLP).
4. **Model yang Dievaluasi:**
   - **Model Utama:** JST Backpropagation 1 *hidden layer* (ReLU, He Normal, Adam, Early Stopping, *Random Search* + 3-fold CV).
   - **Baseline & Ablasi:** Logistic Regression, Random Forest, XGBoost, ANN Standar (16 neuron), DNN 3 lapis (64-32-16), MLP + SMOTE-ENN, serta variasi *5-fold Ensemble* pada kode eksperimen multi-seed.

## Ringkasan Hasil Utama (Data Uji Asli)

### 1. Hasil Naskah (Single Split, `seed=42`)
| Model (Data Latih Asli) | Accuracy (%) | Macro-F1 (%) | F1 Dropout (%) | Avg P@k (%) |
| :--- | :---: | :---: | :---: | :---: |
| **JST Backprop (tuned)** | **77,18** | **69,16** | **77,95** | **93,18** |
| DNN 3 lapis | 77,40 | 70,48 | 79,18 | 92,86 |
| Logistic Regression | 77,06 | 69,69 | 77,28 | 93,37 |
| Random Forest | 76,61 | 66,77 | 78,14 | 92,62 |
| XGBoost | 76,27 | 69,72 | 74,95 | 92,81 |

### 2. Hasil Notebook Eksperimen (Rata-rata 5 Seed: `42, 0, 1, 2, 3`)
| Model (Data Latih Asli) | Accuracy (%) | Macro-F1 (%) | F1 Dropout (%) | Avg P@k (%) |
| :--- | :---: | :---: | :---: | :---: |
| **JST Backprop ensemble** | **78,96** | **71,79** | **80,47** | **94,46** |
| **JST Backprop (tuned)** | **78,94** | **71,66** | **80,82** | **94,00** |
| Logistic Regression | 78,64 | 71,33 | 80,20 | 94,41 |
| Random Forest | 78,01 | 69,91 | 79,29 | 93,18 |
| XGBoost | 77,85 | 71,47 | 78,97 | 93,96 |

> **Temuan Kunci:** Pada kuota bimbingan $k = 10\%$ (89 mahasiswa teratas), JST berhasil menjaring hingga 88 mahasiswa yang benar-benar `Dropout`. Sebaliknya, penggunaan *oversampling* sintetis (SMOTENC) justru menurunkan `Accuracy` dan `F1 Dropout` di seluruh algoritma pada distribusi data uji alami.

## Dependencies

Eksperimen dijalankan menggunakan **Python 3.x** (disarankan melalui Google Colab) dengan pustaka eksternal berikut:

- `numpy` - Komputasi numerik dan manipulasi array
- `pandas` - Pengolahan dataset tabular dan rekap tabel evaluasi
- `scikit-learn` - Split data, prapemrosesan (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`), metrik evaluasi, serta *baseline* (Logistic Regression, Random Forest, MLP)
- `xgboost` - Model *baseline* Gradient Boosting (`XGBClassifier`)
- `imbalanced-learn` - Teknik *resampling* `SMOTENC` dan `SMOTEENN`
- `tensorflow` (termasuk `keras`) - Pembangunan dan pelatihan model JST Backpropagation serta DNN

### Instalasi Lokal

```bash
pip install numpy pandas scikit-learn xgboost imbalanced-learn tensorflow
```

## Cara Menjalankan

1. Unduh dataset dari tautan UCI di atas, lalu pastikan file bernama `data.csv` berada di folder yang sama dengan notebook (atau di `MyDrive/data.csv` jika memakai Google Colab).
2. Buka file notebook eksperimen (`.ipynb`) di Google Colab atau Jupyter Notebook.
3. Jalankan seluruh sel secara berurutan. Progres tiap *seed* otomatis disimpan ke file `checkpoint_eksperimen.pkl` agar aman jika *runtime* terputus.

## Penulis

- **Asyraf Pramudya Azhar AB** - Teknik Komputer, Universitas Negeri Makassar
- **Reefat Rabani Izzan** - Teknik Komputer, Universitas Negeri Makassar
