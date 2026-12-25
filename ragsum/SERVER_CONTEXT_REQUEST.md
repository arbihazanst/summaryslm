# Permintaan: naikkan context window llama-server (qwen4 & gemma4)

## Ringkas

Mohon `llama-server` untuk dua model berikut di-restart dengan context **16384 token per slot**:

| Model | Port | Sekarang (per slot) | Diminta |
|---|---|---|---|
| `qwen4-35b-q4` | 11444 | 4096, 2 slot | `-c 32768 -np 2` (16384/slot) |
| `gemma4-31b` | 11445 | 8192, 1 slot | `-c 32768 -np 2` (16384/slot) |

Contoh:

```bash
llama-server -m <qwen4-35b-q4.gguf> --port 11444 -c 32768 -np 2 -fa on -ctk q8_0 -ctv q8_0
llama-server -m <gemma4-31b.gguf>  --port 11445 -c 32768 -np 2 -fa on -ctk q8_0 -ctv q8_0
```

Catatan:
- `-c` adalah total KV cache dan **dibagi rata ke semua slot `-np`**. Jadi untuk 16384 per slot dengan 2 slot, `-c` harus 32768.
- `-fa on -ctk q8_0 -ctv q8_0` (flash attention + KV cache 8-bit) membuat memori KV sekitar setengah dari f16, jadi context besar lebih mungkin muat di VRAM.
- Kalau VRAM gemma4 tidak cukup untuk 2 slot, `-c 16384 -np 1` juga bisa dipakai. Jumlah slot hanya memengaruhi kecepatan, sedangkan **16384 per slot adalah batas minimum** supaya evaluasi tidak gagal.

## Untuk apa

Kami mengevaluasi 4.036 ringkasan berita bahasa Indonesia dengan RAGAS (faithfulness, answer relevancy, context relevance, summary score). Kedua model dipakai sebagai *judge* dengan **mode thinking aktif**.

Dengan context sekarang, sebagian request berhenti di tengah (`finish_reason: length`) sebelum model selesai berpikir dan menulis jawaban JSON. Akibatnya skor tidak bisa dihitung. Di uji coba kecil, 2 dari 16 metrik gagal karena ini.

## Kenapa 16384 token per slot

Satu request harus memuat **prompt + proses thinking + jawaban** di dalam context satu slot:

| Bagian | Token (perkiraan) | Dasar |
|---|---|---|
| Template prompt RAGAS (instruksi + contoh few-shot) | ~1.500 | prompt bawaan RAGAS |
| Artikel sumber | p50 317–334, p99 925–978, maks 1.903–2.003 | diukur lewat `/tokenize` kedua server, 2.018 artikel |
| Ringkasan yang dinilai | p99 ~230, maks ~2.900 (outlier) | diukur dari data (~5 karakter/token) |
| **Prompt terpanjang** | **~6.400** | template + artikel terpanjang + ringkasan terpanjang |
| Thinking | sampai ~8.000 | di uji coba, thinking >4.000 token sering terpotong |
| Jawaban JSON (mis. verdict per klaim pada faithfulness) | ~1.500 | |
| **Total kasus terburuk** | **~15.900** | dibulatkan ke 16384 |

- **4096 (qwen4 sekarang)** sudah habis untuk prompt + sedikit thinking. Model hampir tidak punya ruang untuk menjawab.
- **8192 (gemma4 sekarang)** cukup untuk prompt, tetapi thinking yang panjang tetap terpotong. Di uji coba, metrik summary_score gagal di sini.
- **16384** memuat kasus terburuk dengan sedikit sisa.
- Lebih besar (24576 atau 32768 per slot) akan lebih aman untuk outlier, tetapi tidak wajib. Kami juga membatasi output di sisi client (`max_tokens`), jadi request tidak akan memakai context tanpa batas.

## Kenapa 2 slot

Evaluasi berjalan dengan 2 request paralel, dan metrik answer relevancy meminta 3 sampel per baris. Dengan 1 slot, request saling menunggu, jadi 4.036 baris × 4 metrik akan jauh lebih lama. Server juga menolak parameter `n` yang lebih besar dari jumlah slot. Di sisi kami ini sudah diatasi dengan mengirim request satu per satu.

## Setelah di-set

Kami cek dengan `GET /props` di kedua port: `default_generation_settings.n_ctx` seharusnya menunjukkan **16384**. Terima kasih!
