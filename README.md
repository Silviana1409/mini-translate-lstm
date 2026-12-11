# Mini Translate LSTM

## Deskripsi Project

*Mini Translate LSTM* adalah aplikasi penerjemah bahasa Inggris ke bahasa Indonesia dan sebaliknya yang menggunakan metode *Long Short-Term Memory (LSTM), salah satu arsitektur Recurrent Neural Network (RNN) dalam Deep Learning. Model dibangun dengan arsitektur *sequence-to-sequence (encoder-decoder) dan dijalankan melalui antarmuka grafis berbasis Python.

## Fitur

- Penerjemahan bahasa Inggris ke Indonesia.
- Penerjemahan bahasa Indonesia ke Inggris.
- Menggunakan model LSTM encoder-decoder.
- Antarmuka grafis (Tkinter) dengan tombol tukar bahasa, Terjemahkan (Ctrl+Enter), Bersihkan, dan Salin hasil.

## Teknologi yang Digunakan

- Python 3.12
- TensorFlow / Keras
- NumPy
- Tkinter
- Long Short-Term Memory (LSTM) dan Deep Learning

## Struktur File

| File | Keterangan |
|------|------------|
| app.py | Menjalankan aplikasi (antarmuka grafis) |
| dataset.py | Korpus paralel kalimat Inggris-Indonesia untuk pelatihan |
| train.py | Proses pelatihan model |
| translator.py | Model LSTM dan proses penerjemahan |
| requirements.txt | Daftar library yang dibutuhkan |
| model/en-id.json, model/id-en.json | Kosakata model (EN-ID dan ID-EN) |
| model/*.weights.h5 | Bobot model hasil pelatihan |

## Cara Menjalankan

1. Pasang *Python 3.12* (TensorFlow belum mendukung Python 3.14).
2. Buka terminal / CMD di folder project, lalu jalankan satu per satu:

bash
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py


3. Tunggu status aplikasi menjadi *"Siap", lalu ketik teks dan klik **Terjemahkan*.

Untuk melatih ulang model: python train.py.

## Catatan

Model dilatih dengan korpus kecil (90 pasang kalimat), sehingga kalimat yang ada di dataset diterjemahkan dengan benar, tetapi kalimat baru sering belum akurat. Untuk hasil lebih baik, tambahkan data pada dataset.py (misalnya dari Tatoeba) lalu latih ulang.

## Anggota Kelompok

1. Silviana Tambun      (223510115)
2. Miranda ButarButar   (223510119)
3. Julianti Br Simamora (223510102)
