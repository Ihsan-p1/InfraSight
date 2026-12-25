# Cek lapangan: temuan dan daftar kerja

Dibuat 25 Desember 2026. File ini berdiri sendiri: baca dari atas, kerjakan bagian 2, lalu isi tabelnya.

## 1. Yang ditemukan

Diukur pada 24 lubang nyata di foto uji A4, dengan `python scripts/check_lens_and_pixels.py`. Pembandingnya garis tepi yang digambar tangan.

| Cara mengukur luas | Meleset (median) | 9 dari 10 di bawah |
|---|---|---|
| Bidang jalan dari kertas A4 (yang dipakai aplikasi) | 13,0% | 42% |
| Menghitung piksel saja | 14,7% | 44% |

- **Di simulasi bedanya besar** (2,5% lawan 32%, `docs/ACCURACY.md`). **Di foto nyata bedanya kecil.** Jadi angka simulasi jangan dipakai sebagai
  bukti bahwa aplikasi seakurat itu di jalan.
- **Lensa yang ditebak ikut berpengaruh.** Foto uji tidak menyimpan data lensa, jadi aplikasi menganggap 26 mm. Kalau lensanya sebenarnya
  lain, luasnya berubah:

| Lensa sebenarnya | Luas berubah (median) | 9 dari 10 di bawah |
|---|---|---|
| 20 mm | 9,3% | 32% |
| 35 mm | 4,5% | 15% |
| 50 mm | 7,1% | 21% |

- **Yang belum bisa dijawab:** cara mana yang lebih dekat ke ukuran asli. Garis tangan melewati hitungan yang sama dengan aplikasi. Hanya
  meteran yang bisa menjawab.

## 2. Yang perlu dikerjakan di lapangan

Target pertama 10 lubang. Pilih tempat yang aman dari lalu lintas, misalnya jalan kampus, parkiran, atau gang. Jangan berdiri di jalur kendaraan.

Bawa: HP, kertas A4 yang masih rata, meteran, penggaris, kayu atau mistar lurus, dan tabel di bawah.

Untuk tiap lubang:

1. Ukur **panjang** (sisi terpanjang) dan **lebar** (tegak lurus dari panjang) dengan meteran, dalam cm.
2. Letakkan kayu lurus melintang di atas lubang, lalu ukur **kedalaman** paling dalam dengan penggaris.
3. **Tulis angkanya di tabel sebelum membuka aplikasi,** supaya hasil aplikasi tidak memengaruhi ukuranmu.
4. Letakkan kertas A4 rata di samping lubang. Seluruh kertas harus terlihat dan tidak tertutup apa pun.
5. Foto dari jarak sekitar 1 m, dengan kamera utama, tanpa zoom. Satu lagi dari sekitar 2 m.
6. Kirim foto aslinya ke laptop lewat kabel atau Drive, jangan lewat WhatsApp. WhatsApp menghapus data lensa.

Kalau lubangnya tidak bulat, foto juga meteran yang terbentang di atasnya, supaya luasnya bisa dihitung lebih teliti nanti.

## 3. Tabel ukuran

| No | Nama file foto | Panjang (cm) | Lebar (cm) | Dalam (cm) | Basah atau kering | Ketemu oleh aplikasi? | Luas dari aplikasi (cm²) |
|---|---|---|---|---|---|---|---|
| 1 | | | | | | | |
| 2 | | | | | | | |
| 3 | | | | | | | |
| 4 | | | | | | | |
| 5 | | | | | | | |
| 6 | | | | | | | |
| 7 | | | | | | | |
| 8 | | | | | | | |
| 9 | | | | | | | |
| 10 | | | | | | | |

Dua kolom terakhir diisi setelah semua lubang selesai diukur.

## 4. Setelah tabelnya terisi

- Bandingkan panjang dan lebar dari aplikasi dengan meteran, untuk bidang jalan dan untuk hitungan piksel.
- Tulis hasilnya di `docs/ACCURACY.md`: baris "Area against a tape measure" di sana sekarang masih "not measured".
- Perbaiki juga langkah 3 di bagian "How area and volume are calculated" di file yang sama. Kalimatnya hanya menyebut angka simulasi.
- Sepuluh lubang belum cukup untuk angka pasti. Sebut jumlahnya setiap kali hasilnya dipakai.
