# Run Summarization Models dari Terminal

README ini untuk menjalankan `run_summarization_models.py` tanpa notebook.

Model aktif sekarang hanya:

```text
aisingapore/Gemma-SEA-LION-v4.5-E2B-IT
```

Empat model lama tetap disimpan sebagai komentar di script dan notebook, tetapi tidak dijalankan:

```text
aisingapore/Qwen-SEA-LION-v4-4B-VL
aisingapore/Gemma-SEA-LION-v4-4B-VL
Qwen/Qwen3-4B
google/gemma-4-E4B
```

Untuk model aktif, script menghasilkan 2 file Excel:

1. Liputan6 dengan prompt abstraktif
2. IndoSum dengan prompt ekstraktif

Kolom output:

```text
paragraphs, summary, predicted_summary, runtime_seconds
```

`runtime_seconds` berisi waktu proses per baris yang baru dibuat. Kalau baris lama dilewati saat resume dan file sebelumnya belum punya runtime, nilainya dibiarkan kosong.

## 1. Siapkan File

Letakkan file berikut di folder yang sama dengan script, atau jalankan terminal dari folder yang berisi file input:

```text
sum_liputan6_by_model_gemma3_(1b)_all_data_treshold_0.5.xlsx
sum_indosum_by_model_gemma3_(1b)_0_1000.xlsx
run_summarization_models.py
```

Script hanya memakai kolom `paragraphs` sebagai input model. Kolom `summary` hanya disalin sebagai label pembanding.

## 2. Install Library

Di terminal:

```bash
pip install -U "transformers>=4.57.0" accelerate safetensors torch pandas openpyxl tqdm
```

Kalau model meminta login Hugging Face:

```bash
huggingface-cli login
```

## 3. Cara Running di Windows

Masuk ke folder project:

```powershell
cd "D:\Codingan Pribadi\KERJA\VIbe Coding\Summarization"
```

Jalankan semua data:

```powershell
python run_summarization_models.py
```

Jalankan hanya 1000 data pertama:

```powershell
python run_summarization_models.py 1000
```

Jalankan hanya 10 data pertama untuk tes cepat:

```powershell
python run_summarization_models.py 10
```

Argumen script hanya `jumlah_data`. Jika argumen dikosongkan, script memproses seluruh baris data, tidak termasuk header kolom Excel.

## 4. Cara Running di Google Colab

Upload 3 file ke `/content`:

```text
run_summarization_models.py
sum_liputan6_by_model_gemma3_(1b)_all_data_treshold_0.5.xlsx
sum_indosum_by_model_gemma3_(1b)_0_1000.xlsx
```

Install library:

```python
!pip install -U "transformers>=4.57.0" accelerate safetensors torch pandas openpyxl tqdm
```

Jalankan semua data:

```python
!python /content/run_summarization_models.py
```

Jalankan 1000 data:

```python
!python /content/run_summarization_models.py 1000
```

## 5. Nama Output

Jika menjalankan:

```bash
python run_summarization_models.py 1000
```

Output yang dibuat:

```text
sum_liputan6_by_model_gemma_sea_lion_v4_5_e2b_it_1000_sealion.xlsx
sum_indosum_by_model_gemma_sea_lion_v4_5_e2b_it_1000_sealion.xlsx
```

Jika argumen jumlah data dikosongkan, suffix `1000` diganti menjadi `all_data`.

## 6. Resume Saat Dijalankan Ulang

Script otomatis membaca file output yang namanya sama. Kalau `predicted_summary` di baris tertentu sudah terisi, baris itu dilewati dan tidak dibuat ulang.

Contoh:

```powershell
python run_summarization_models.py 1000
```

Jika proses berhenti di tengah, jalankan lagi perintah yang sama. Script akan melanjutkan file `..._1000_sealion.xlsx` dari baris yang belum punya `predicted_summary`.

Kalau argumen diganti, misalnya dari `1000` menjadi `10` atau dari `1000` menjadi kosong, nama output ikut berbeda sehingga resume memakai file output yang berbeda juga.

## 7. Catatan Penting

- `MAX_NEW_TOKENS` di script dibiarkan sebagai konstanta, bukan argumen terminal.
- Script menyimpan progres setiap 25 baris.
- Output Excel memakai wrap text agar `predicted_summary` tidak tampak terpotong di Excel.
- Semua file output dibuat di folder terminal sedang berjalan.
