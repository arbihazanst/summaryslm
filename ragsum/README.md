# Ragsum — evaluasi ringkasan dengan Qwen4 dan Gemma4

Evaluasi ringkasan yang sudah tersedia. Ringkasan baru dibuat terpisah dengan `summarize.py`.
Input wajib `paragraphs` dan `predicted_summary`, CSV UTF-8 atau XLSX (sheet pertama).
Default memakai empat CSV IndoSum/Liputan6, Gemma3 1B/Qwen3 1.7B di folder induk.
Setiap CSV aktual berisi 1.009 baris: total 4.036, bukan 4.000. `--limit` berlaku per file.

## Model dan koneksi

| Peran | `--judge` | Model |
|---|---|---|
| Judge | `qwen4` | `qwen4-35b` |
| Judge | `gemma4` | `gemma4-31b` |
| Embedding | - | `embeddinggemma-2` |

Semua lewat DeepTalk API, `https://llms.deeptalk.id/v1`, dengan satu API key. Tidak perlu SSH.
Di server sendiri, `DEEPTALK_BASE_URL=http://127.0.0.1:4546/v1` di `ragsum/.env` mengganti alamat itu untuk semua script
kecuali `evaluate.py` langsung. `run.json` tetap mencatat alamat publik, jadi hasil lama bisa dilanjutkan.
`--judge` wajib. Output default ke `ragsum/outputs/<judge>/`, jadi hasil kedua judge terpisah.
`evaluate.py` memakai mode thinking bawaan server; `evaluate_nothink.py` mematikannya.

## Instalasi dan konfigurasi

Dari root generatesummary, gunakan Python 3.10+:

```powershell
python -m venv ragsum/.venv
.\ragsum\.venv\Scripts\Activate.ps1
python -m pip install -r ragsum/requirements.txt
```

Gunakan environment `DEEPTALK_API_KEY`, atau masukkan key pada prompt tersembunyi setiap run.
Opsional salin `.env.example` menjadi `ragsum/.env`, lalu isi di komputer sendiri.
File `.env` dan outputs diabaikan Git; tidak ada kredensial nyata dalam source.

## Menjalankan

```powershell
# Offline: periksa empat input tanpa API atau output baru
python ragsum/evaluate.py --judge qwen4 --dry-run

# Uji model, JSON sederhana, dan embedding tanpa evaluasi dataset
python ragsum/evaluate.py --judge qwen4 --check

# Pilot 3 baris per file, 12 baris total
python ragsum/evaluate.py --judge qwen4 --limit 3

# Semua baris; hasil pilot pada konfigurasi sama dipakai kembali
python ragsum/evaluate.py --judge qwen4

# Resume pekerjaan terputus dan ulangi metrik yang error
python ragsum/evaluate.py --judge qwen4 --retry-errors

# Tanpa thinking: opsi sama, output ke outputs/<judge>_nothink/
python ragsum/evaluate_nothink.py --judge qwen4 --limit 3

# File tertentu, mulai baris data 30, sebanyak 10 baris
python ragsum/evaluate.py 'input.csv' --judge gemma4 --start 30 --limit 10

python -m unittest discover -s ragsum -p 'test_*.py'
```

Default 2 worker baris, 300 detik per metrik, maksimum 10240 token output model (termasuk thinking).
Gunakan `--workers`, `--timeout`, `--max-tokens` bila diperlukan, dengan output-dir baru
setelah perubahan konfigurasi. Timeout membatasi metrik async dan setiap request;
retry request embedding sinkron dapat membuat durasi aktual melampaui timeout metrik.
Tidak ada pemotongan teks input secara diam-diam. Error layanan/context length tercatat.
Code, input, versi library, dan konfigurasi masuk fingerprint: perubahan menolak resume
ke folder lama. `--limit`/`--start` boleh berubah untuk memperluas pilot menjadi run penuh.

### Run panjang di server Linux (tmux)

```bash
bash ragsum/tmux.sh 300   # 300 baris pertama per file, kedua judge, tanpa thinking
bash ragsum/tmux.sh all   # semua baris, melanjutkan hasil 300
tmux attach -t ragsum_nothink
```

Persiapan AlmaLinux 8/9 (Python bawaannya di bawah 3.10), dari root generatesummary:

```bash
sudo dnf install -y tmux python3.11
python3.11 -m venv ragsum/.venv
ragsum/.venv/bin/python -m pip install -r ragsum/requirements.txt
cp ragsum/.env.example ragsum/.env   # lalu isi DEEPTALK_API_KEY
ragsum/.venv/bin/python ragsum/evaluate_nothink.py --judge qwen4 --check
```

Di AlmaLinux 10 pakai `python3` bawaan (3.12) sebagai pengganti `python3.11`.

Perintah yang sama dipakai untuk resume;
tutup dulu sesi lama dengan `tmux kill-session -t ragsum_nothink`.

## Judge GPT-OSS 120B

`evaluate_gptoss.py` memakai `gpt-oss-120b-exl3` (EXL3 2.6bpw) di endpoint dan API key yang sama. Opsinya sama dengan
`evaluate.py`, tanpa `--judge`. Reasoning GPT-OSS tidak bisa dimatikan, hanya diatur: `--reasoning-effort low` (default),
`medium` atau `high`. Output ke `outputs/gptoss_<effort>/`, timeout default 900 detik per metrik.

```bash
ragsum/.venv/bin/python ragsum/evaluate_gptoss.py --check                       # koneksi dan JSON
ragsum/.venv/bin/python ragsum/evaluate_gptoss.py --limit 3 --retry-errors      # pilot, 12 baris
ragsum/.venv/bin/python ragsum/evaluate_gptoss.py --limit 300 --retry-errors    # artikel yang sama dengan judge lain
ragsum/.venv/bin/python ragsum/compare_judges.py --limit 300                    # bandingkan, tanpa API
ragsum/.venv/bin/python ragsum/evaluate_gptoss.py --retry-errors                # semua baris, setelah hasil 300 bagus
```

- `WAKTU` menunjukkan kecepatan per baris, `KECEPATAN` kecepatan server. Satu baris butuh sekitar 10 panggilan model.
  `--workers` mengubah jumlah baris bersamaan tetapi masuk fingerprint, jadi pilih sebelum run panjang.
- Baris `REASONING:` di akhir run menunjukkan apakah reasoning dipisah server dari jawaban. Reasoning yang bocor ke
  jawaban dibuang; tanpa ini context relevance bisa mengambil angka dari reasoning. Tanpa jawaban final = error, bukan skor.
- Kuantisasi, backend, dan gateway di `run.json` (`judge_setup`) berasal dari pemilik server, tidak diperiksa lewat API.
  Ubah `JUDGE_SETUP` di script jika server berubah.
- `compare_judges.py` hanya memakai baris yang berhasil di semua judge. Skor 0 pada GPT-4.1 lama dianggap kosong,
  karena sering berasal dari panggilan yang gagal. Hasilnya `outputs/perbandingan_judge.csv` dan `perbandingan_spearman.csv`.

## Ringkasan baru dari Qwen4 35B dan Gemma4 31B

`summarize.py` meringkas 1.009 artikel yang sama per dataset: Liputan6 dengan prompt abstraktif dan IndoSum dengan prompt
ekstraktif, seperti ringkasan yang sudah ada (2 file per model). `--prompt` memilih prompt lain. Prompt diambil dari
`run_summarization_models.py`; thinking dimatikan, temperature 0.

```bash
ragsum/.venv/bin/python ragsum/summarize.py --model gemma4 --limit 3   # pilot, 6 ringkasan
ragsum/.venv/bin/python ragsum/summarize.py --model gemma4             # semua; perintah sama untuk resume
ragsum/.venv/bin/python ragsum/summarize.py --model qwen4

# Nilai semua ringkasan baru: GPT-OSS untuk semua, Qwen4 dan Gemma4 saling menilai
ragsum/.venv/bin/python ragsum/evaluate_gptoss.py ragsum/summaries/{sum_liputan6_*_abstraktif,sum_indosum_*_ekstraktif}.csv --retry-errors
ragsum/.venv/bin/python ragsum/evaluate_nothink.py ragsum/summaries/{sum_liputan6_*gemma4*_abstraktif,sum_indosum_*gemma4*_ekstraktif}.csv --judge qwen4 --retry-errors
ragsum/.venv/bin/python ragsum/evaluate_nothink.py ragsum/summaries/{sum_liputan6_*qwen4*_abstraktif,sum_indosum_*qwen4*_ekstraktif}.csv --judge gemma4 --retry-errors
ragsum/.venv/bin/python ragsum/compare_judges.py
```

- Hasil di `summaries/<nama>.csv`, dengan setting lengkap di `summaries/<nama>/run.json`. CSV baru ditulis setelah semua
  artikel berhasil, karena isi CSV masuk fingerprint judge. Ringkasan terpotong atau kosong dicatat sebagai error.
- `evaluate_nothink.py`, `evaluate_gptoss.py`, dan `geval.py` menolak model yang menilai ringkasannya sendiri, dan
  `compare_judges.py` melewatinya. **`evaluate.py` tidak memeriksa ini**, karena mengubahnya membuat hasil lama tidak bisa
  dilanjutkan; jangan pakai langsung untuk file di `summaries/`.
- Ringkasan yang menyalin utuh satu bagian artikel otomatis mendapat context relevance 0 dari RAGAS. `summarize.py`
  mencetak jumlahnya; perhatikan terutama pada prompt ekstraktif.

## G-Eval dan tabel rekap

G-Eval memakai DeepEval `SummarizationMetric` (threshold 0.5) seperti `DeepEval_Summarization.ipynb`,
di venv terpisah karena versi `openai`-nya bentrok dengan RAGAS:

```powershell
python -m venv ragsum/.venv-geval
ragsum/.venv-geval/Scripts/python -m pip install -r ragsum/requirements-geval.txt

# Pilot, lalu semua baris (perintah yang sama juga untuk resume)
ragsum/.venv-geval/Scripts/python ragsum/geval.py --judge qwen4 --limit 10
ragsum/.venv-geval/Scripts/python ragsum/geval.py --judge qwen4

# Tabel dari hasil yang sudah tersimpan, tanpa API
python ragsum/recap.py --limit 10
```

Hasil G-Eval ada di `outputs/geval_<judge>/`. `recap.py` membaca RAGAS dari `outputs/qwen4/` dan
`outputs/gemma4_t900/`, lalu menulis `outputs/rekap_tabel1.csv` dan `outputs/rekap_tabel2.csv`.

- Hanya baris yang keempat metrik RAGAS-nya berhasil yang dihitung; jumlahnya di kolom `sample`.
- RAGSUM_F1 = harmonic mean dari rata-rata faithfulness dan rata-rata context relevance.
- `Geval_Sum(%)` = persentase baris dengan skor >= 0.5; `Geval_Summarization` = rata-rata skor.
- Runtime = jumlah durasi per baris/metrik, bukan wall time; dengan 2 worker wall time lebih singkat.
- ROUGE diambil dari CSV input, tidak dihitung ulang.

## Visualisasi

`python ragsum/visualize.py` menggambar hasil tanpa thinking (`outputs/<judge>_nothink/`) ke
`ragsum/visualization/`: empat PNG dan `ringkasan.csv`, tanpa API. Hanya baris yang berhasil di kedua
judge yang dihitung. Skor GPT-4.1 diambil dari CSV input; answer relevancy-nya tidak tersedia.

## Protokol metrik

RAGAS 0.4.3 dan API metrik legacy dipin agar pemetaan notebook `Ragas_Sum_GPT_Report.ipynb`
tetap eksplisit. API legacy deprecated; migrasi versi membutuhkan run pembanding baru.

| Kolom output | Input RAGAS | Model |
|---|---|---|
| `answer_relevancy` | user_input=paragraphs, response=predicted_summary | Judge + embedding |
| `faithfulness` | user_input=paragraphs, response=predicted_summary, retrieved_contexts=[paragraphs] | Judge |
| `nv_context_relevance` | user_input=paragraphs, retrieved_contexts=[predicted_summary] | Judge |
| `summary_score` | response=predicted_summary, reference_contexts=[paragraphs] | Judge |

Answer relevancy strictness=3. Summary score memakai length_penalty=True, coeff=0.5.
Chat default temperature=0; ContextRelevance memakai temperature=0.1 dari RAGAS.
Prompt mengikuti implementasi RAGAS asli, tanpa terjemahan/custom rubric.

Pemetaan relevancy ini dipertahankan untuk mengikuti notebook: paragraf sumber diperlakukan
sebagai query, dan ringkasan sebagai konteks pada context relevance. Ini adaptasi eksperimen
summarization, bukan evaluasi retrieval dengan pertanyaan asli. Pada RAGAS 0.4.3,
ContextRelevance dapat mengembalikan 0 tanpa LLM bila ringkasan merupakan substring teks sumber.
Interpretasikan khususnya hasil ekstraktif dengan keterbatasan ini.

Hasil lama GPT-4.1 dan hasil baru berbeda judge dan embedding. Jangan mengatribusikan
seluruh selisih answer_relevancy hanya pada judge. Bobot/checkpoint server belum dipin;
metadata model ID tidak membuktikan bobot yang identik pada run berikutnya.

## Output dan resume

`ragsum/outputs/<judge>/` berisi subfolder per input:

- `scores.csv`: teks input, skor baru, status/error dan waktu per metrik; kolom lama memakai
  awalan `previous_`, termasuk RAGAS GPT-4.1, G-Eval, ROUGE, threshold, status.
- `checkpoint.jsonl`: ditulis dan di-flush setelah setiap metrik; resume melewati skor sukses.
- `run.json`: hash input/kode, identitas model, endpoint, dan konfigurasi tanpa API key.
- `summary.json`: mean hanya skor sukses, jumlah sukses/error/pending per metrik.
- `report.json` pada folder run: rekap semua file setelah run selesai.

`evaluate.py` tidak menghitung ulang G-Eval atau ROUGE. Dua kolom wajib cukup untuk empat metrik RAGAS;
ROUGE memerlukan ringkasan referensi. Runtime adalah durasi metrik, bukan waktu generasi ringkasan.
`runtime_seconds` di CSV menjumlah durasi percobaan terakhir setiap metrik; bukan wall time batch.
Skor gagal kosong, tidak diisi 0. Nilai 0 yang valid tetap dihitung dalam mean.
Ctrl+C menyisakan checkpoint; jalankan perintah sama untuk resume. Error tersimpan baru diulang
dengan `--retry-errors`. Exit code 0=selesai, 2=ada baris gagal, 1=fatal, 130=dihentikan.

Dokumentasi: [RAGAS relevancy](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/),
[RAGAS summarization](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/summarization_score/),
[Open WebUI embeddings](https://docs.openwebui.com/reference/api-endpoints/).
