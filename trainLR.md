### Di Balik Layar: Proses Pelatihan (Training) Logistic Regression

Saat kode menjalankan perintah `model.fit()`, mesin tidak menebak secara ajaib, melainkan melakukan proses pencarian bobot ($w$) dan bias ($b$) terbaik menggunakan algoritma **Gradient Descent**. Berikut adalah alur matematisnya:

#### Tahap 1: Inisialisasi Awal
Mesin memulai dengan asumsi kosong (tanpa prasangka). Semua nilai bobot kata dan bias diatur menjadi nol (atau angka acak yang sangat kecil).
* $w_1, w_2, \dots, w_n = 0$
* $b = 0$

#### Tahap 2: Forward Propagation (Menebak Hasil Sementara)
Mesin mengambil satu kalimat dari data latih (misal: "Muka kamu aneh"), lalu mencoba memprediksinya menggunakan bobot sementara tersebut.

1. **Skor Linear:** $$z = (x_1w_1 + x_2w_2 + \dots + x_nw_n) + b$$
2. **Probabilitas (Sigmoid):** $$\hat{y} = \frac{1}{1 + e^{-z}}$$
*(Di mana $\hat{y}$ adalah probabilitas tebakan mesin, mulai dari 0.0 hingga 1.0)*

#### Tahap 3: Menghitung Kesalahan (Loss Function)
Mesin membandingkan **tebakannya ($\hat{y}$)** dengan **kunci jawaban asli ($y$)**. Kunci jawaban hanya bernilai $1$ (Bullying) atau $0$ (Bukan Bullying). 

Untuk menghitung seberapa meleset tebakan tersebut, Logistic Regression menggunakan fungsi kesalahan yang disebut **Binary Cross-Entropy (Log Loss)**:

$$L = -\frac{1}{N} \sum_{i=1}^{N} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

* Jika mesin menebak 0.9 dan jawaban aslinya 1, nilai Kesalahan ($L$) sangat kecil.
* Jika mesin menebak 0.1 tapi jawaban aslinya 1, nilai Kesalahan ($L$) akan meledak menjadi sangat besar (mesin mendapat "hukuman" berat).

#### Tahap 4: Memperbaiki Diri (Gradient Descent)
Agar kesalahannya mengecil di tebakan berikutnya, mesin menggunakan kalkulus (turunan parsial) untuk mencari tahu ke arah mana bobot dan bias harus digeser.

1. **Menghitung Arah Kemiringan (Gradient):**
   * Gradien untuk bobot: $\frac{\partial L}{\partial w} = \frac{1}{N} \sum (\hat{y}_i - y_i) \cdot x_i$
   * Gradien untuk bias: $\frac{\partial L}{\partial b} = \frac{1}{N} \sum (\hat{y}_i - y_i)$

2. **Update Nilai Bobot dan Bias:**
   Nilai yang lama akan diperbarui dengan cara dikurangi oleh nilai gradien yang dikalikan dengan kecepatan belajar mesin (**Learning Rate** / $\alpha$).
   * $w_{baru} = w_{lama} - \alpha \frac{\partial L}{\partial w}$
   * $b_{baru} = b_{lama} - \alpha \frac{\partial L}{\partial b}$

#### Tahap 5: Iterasi (Epochs)
Tahap 2 hingga 4 diulangi terus-menerus ribuan kali (berputar pada *looping* iterasi) untuk seluruh data latih. Proses akan berhenti ketika nilai Kesalahan (Log Loss) sudah mencapai titik terendah dan nilai bobot ($w$) tidak lagi berubah secara signifikan. 

Pada titik konvergensi inilah, model disebut sudah **"Trained"** dan siap digunakan untuk memprediksi data baru!