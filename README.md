# Klasifikasi Tingkat Obesitas dengan PySpark MLlib

Tugas Infrastruktur dan Platform Untuk Sains Data*: mengolah dataset dengan **PySpark**, mengeksplorasi data dengan **operator RDD**, lalu membandingkan empat algoritma klasifikasi bawaan **Spark MLlib** untuk memprediksi tujuh kelas tingkat obesitas.

## Anggota Kelompok

| Nama | NIM | Tugas / Model |
|---|---|---|
| *Tessagyani Divanty Tode* | *108102500052* | Random Forest |
| *Raihana Nisyapuri Ardaniswari* | *108102500007* | Logistic Regression |
| *Nafisha Khayla Setya Nugraha* | *108102500001* | Decision Tree |
| *Ni Made Sintia Prastini* | *108102500009* | Naive Bayes |

## Dataset

- **Sumber:** *Estimation of Obesity Levels Based on Eating Habits and Physical Condition* (Palechor & De la Hoz Manotas, 2019), UCI Machine Learning Repository. DOI: [10.24432/C5H31Z](https://doi.org/10.24432/C5H31Z).
- **Berkas mentah:** `ObesityDataSet_raw_and_data_sinthetic.csv` (2.111 baris, 17 kolom).
- **Berkas bersih:** `obesity_clean_split.csv` (2.087 baris, 21 kolom). Sebanyak 24 baris duplikat eksak dihapus.
- **Target:** `label` (0 sampai 6) dari kolom `NObeyesdad`: Insufficient Weight, Normal Weight, Overweight Level I, Overweight Level II, Obesity Type I, Obesity Type II, Obesity Type III.
- **Fitur numerik:** `Age`, `Height`, `Weight`, `FCVC`, `NCP`, `CH2O`, `FAF`, `TUE`.
- **Fitur kategorikal:** `Gender`, `family_history_with_overweight`, `FAVC`, `CAEC`, `SMOKE`, `SCC`, `CALC`, `MTRANS`.
- **Kolom bantu (bukan fitur):** `row_id`, `NObeyesdad`, `split`, `fold`.

**Pembagian data** (dibuat di notebook pembersihan, deterministik dengan `xxhash64(row_id, seed=42)`):

| Bagian | Jumlah |
|---|---|
| Data latih (`split = train`) | 1.671 |
| Data uji (`split = test`) | 416 |
| Fold validasi silang pada data latih (`fold` 0 sampai 4) | 338 / 335 / 334 / 333 / 331 |

> **Catatan:** menurut pembuat dataset, 77% data dibangkitkan dengan SMOTE dan hanya 23% dikumpulkan lewat survei. Skor pada data uji kemungkinan lebih optimistis daripada kinerja pada individu nyata yang baru.


## Cara Menjalankan (Google Colab)

Tidak perlu instalasi di lokal.

1. Buka [Google Colab](https://colab.research.google.com) lalu **File → Upload notebook**.
2. *(Opsional)* Jalankan `clean_split.ipynb` dengan berkas mentah untuk membuat ulang `obesity_clean_split.csv`. Kalau tidak, pakai berkas bersih yang sudah ada.
3. Jalankan notebook model yang diinginkan dengan **Runtime → Run all**, lalu upload `obesity_clean_split.csv` saat diminta.
4. Setiap notebook menyimpan `hasil_<model>.csv` dan `grafik_<model>.zip`.

Versi PySpark yang tercatat di notebook: 4.0.5 (pembersihan dan Naive Bayes) serta 4.2.1 (Random Forest dan Decision Tree).

## Metodologi

1. **Eksplorasi data dengan RDD:** `map`, `filter`, `flatMap`, `reduceByKey`, `groupByKey`, `mapValues`, `sortBy`, `sortByKey`, `distinct`, `countByValue`, `aggregate`, `reduce`, `take`, dan `count`.
2. **Praproses (Spark ML Pipeline), sama untuk semua model:** `StringIndexer` (`handleInvalid="keep"`), `OneHotEncoder`, lalu `VectorAssembler`.
3. **Pembagian data:** semua model memakai kolom `split` yang sama dan dievaluasi pada 416 data uji yang sama.
4. **Tuning:** `CrossValidator` 5 lipatan dengan `foldCol="fold"` dan metrik pemilih F1. Data uji tidak dipakai selama tuning.
5. **Evaluasi:** Accuracy, Precision, Recall, F1 (rata-rata terbobot), dan ROC AUC one-vs-rest (macro dan weighted). Fungsi `evaluate_model()` sama di semua notebook.

| Model | Grid hyperparameter | Parameter terbaik | Baseline |
|---|---|---|---|
| Random Forest | `numTrees` [50, 100]; `maxDepth` [5, 10] | 100 pohon; kedalaman 10 | 20 pohon; kedalaman 5 |
| Logistic Regression | `regParam` [0,0; 0,01; 0,1; 0,5; 1,0]; `elasticNetParam` [0,0; 0,5; 1,0] | `regParam` 0,0; `elasticNetParam` 0,0 | sama dengan terbaik |
| Decision Tree | `maxDepth` [5, 10, 15]; `minInstancesPerNode` [1, 2, 5] | kedalaman 15; `minInstancesPerNode` 1 | kedalaman 5 |
| Naive Bayes (multinomial) | `smoothing` [0,001; 0,01; 0,1; 0,5; 1,0; 2,0; 5,0; 10,0] | `smoothing` 0,001 | `smoothing` 1,0 |

## Hasil

Evaluasi pada 416 data uji:

| Model | Accuracy | Precision | Recall | F1 | ROC AUC (macro) |
|---|---|---|---|---|---|
| Random Forest | 0,9399 | 0,9404 | 0,9399 | 0,9399 | 0,9944 |
| Logistic Regression | 0,9375 | 0,9388 | 0,9375 | 0,9369 | 0,9898 |
| Decision Tree | 0,9255 | 0,9262 | 0,9255 | 0,9252 | 0,9560 |
| Naive Bayes | 0,6250 | 0,6155 | 0,6250 | 0,6105 | 0,9117 |

Pengaruh tuning (baseline ke tuned, Accuracy pada data uji): Random Forest 0,8221 → 0,9399; Decision Tree 0,7788 → 0,9255; Naive Bayes 0,6202 → 0,6250; Logistic Regression tidak berubah (0,9375).

**Temuan utama**
- Random Forest unggul di semua metrik, tetapi selisihnya dengan Logistic Regression hanya **1 sampel** (391 berbanding 390 benar dari 416), sehingga tidak bermakna secara statistik.
- Kedalaman pohon adalah faktor penentu bagi model berbasis pohon. Parameter terbaik Decision Tree (kedalaman 15) berada di batas atas grid, jadi pohon yang lebih dalam masih mungkin memberi hasil berbeda.
- Naive Bayes jauh tertinggal karena asumsi independensi fitur dilanggar (misalnya `Weight` dan `Height` berkorelasi). Model ini paling lemah pada kelas `Obesity_Type_I` (recall 0,29).
- Kesalahan semua model terkonsentrasi di kelas tengah (`Normal_Weight`, `Overweight_Level_I`, `Overweight_Level_II`), sedangkan `Obesity_Type_III` dikenali sempurna oleh keempat model.
- `Weight` adalah fitur terpenting (sekitar 0,31 pada Random Forest). Hal ini wajar karena label diturunkan dari BMI.

## Keterbatasan

- Sebagian besar data bersifat sintetik (SMOTE), sehingga skor kemungkinan optimistis.
- Satu kali pembagian data dengan 416 sampel uji (margin ketidakpastian akurasi sekitar ±2,3 poin).
- `Weight` dan `Height` ikut dipakai sebagai fitur, padahal label diturunkan dari keduanya.
- Grid tuning kecil dan berbeda tiap model.


## Tools

Python 3, PySpark (Spark MLlib), pandas, matplotlib, seaborn, scikit-learn, Google Colab.
