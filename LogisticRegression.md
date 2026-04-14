### Studi Kasus: Prediksi Analisis Sentimen (TF-IDF ke Logistic Regression)

**Kalimat Input:** "Muka kamu aneh"

---

#### Tahap 1: Ekstraksi Fitur (Perhitungan TF-IDF)
Misalkan dataset terdiri dari **1.000 komentar** ($N = 1000$).
Rumus dasar TF-IDF: 
$$TF\text{-}IDF = TF \times \log_{10}\left(\frac{N}{DF}\right)$$

**1. Kata "muka"**
* **TF:** $1$
* **DF:** $100$
* **IDF:** $\log_{10}\left(\frac{1000}{100}\right) = \log_{10}(10) = 1.0$
* **Skor TF-IDF ($x_1$):** $1 \times 1.0 = \mathbf{1.0}$

**2. Kata "kamu"**
* **TF:** $1$
* **DF:** $500$
* **IDF:** $\log_{10}\left(\frac{1000}{500}\right) = \log_{10}(2) \approx 0.3$
* **Skor TF-IDF ($x_2$):** $1 \times 0.3 = \mathbf{0.3}$

**3. Kata "aneh"**
* **TF:** $1$
* **DF:** $50$
* **IDF:** $\log_{10}\left(\frac{1000}{50}\right) = \log_{10}(20) \approx 1.3$
* **Skor TF-IDF ($x_3$):** $1 \times 1.3 = \mathbf{1.3}$

---

#### Tahap 2: Ingatan Model (Bobot Logistic Regression)
Dari hasil *training*, model telah mempelajari bobot ($w$) dan bias ($b$):
* Bobot "muka" ($w_1$) = $0.5$
* Bobot "kamu" ($w_2$) = $0.1$
* Bobot "aneh" ($w_3$) = $2.5$
* Bias ($b$) = $-1.0$

---

#### Tahap 3: Menghitung Skor Linear ($z$)
Model mengalikan nilai TF-IDF dengan Bobot, lalu menjumlahkannya dengan Bias:

$$z = (x_1 \times w_1) + (x_2 \times w_2) + (x_3 \times w_3) + b$$
$$z = (1.0 \times 0.5) + (0.3 \times 0.1) + (1.3 \times 2.5) - 1.0$$
$$z = 0.5 + 0.03 + 3.25 - 1.0$$
$$z = \mathbf{2.78}$$

---

#### Tahap 4: Penentuan Vonis Akhir (Fungsi Sigmoid)
Skor mentah $z$ dimasukkan ke Fungsi Sigmoid untuk diubah menjadi probabilitas ($P$):

$$P = \frac{1}{1 + e^{-z}}$$
$$P = \frac{1}{1 + e^{-2.78}}$$

*(Diketahui nilai $e^{-2.78} \approx 0.062$)*

$$P = \frac{1}{1 + 0.062}$$
$$P = \frac{1}{1.062} \approx \mathbf{0.941}$$

### Kesimpulan
Hasil probabilitas akhir adalah **0.941** atau **94.1%**.
Karena nilai ini jauh di atas ambang batas (50%), maka Logistic Regression memutuskan bahwa komentar *"Muka kamu aneh"* masuk ke dalam kelas **Negatif (Cyberbullying)**.











