#!/usr/bin/env bash
# RAGSUM tanpa thinking di tmux: satu window per judge, jalan bersamaan.
#   bash ragsum/tmux.sh 300   300 baris pertama per file (4 file = 1.200 baris per judge)
#   bash ragsum/tmux.sh all   semua baris (4.036 per judge), melanjutkan hasil 300
# Jalankan perintah yang sama lagi untuk resume dan mengulang metrik yang error.
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-}" in
    300) limit='--limit 300' ;;
    all) limit='' ;;
    *) echo "Pemakaian: bash $0 300|all" >&2; exit 1 ;;
esac

session=ragsum_nothink
command -v tmux >/dev/null || { echo 'tmux belum terpasang' >&2; exit 1; }
[ -x .venv/bin/python ] || { echo 'ragsum/.venv belum ada; lihat Instalasi di README.md' >&2; exit 1; }
# Both modes write to the same checkpoint, so only one may run at a time.
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Sesi $session masih ada. Lihat: tmux attach -t $session" >&2
    echo "Jika sudah selesai, tutup dulu: tmux kill-session -t $session" >&2
    exit 1
fi

mkdir -p outputs
run() {
    echo ".venv/bin/python evaluate_nothink.py --judge $1 $limit --retry-errors 2>&1 | tee -a outputs/$1_nothink.log; exec bash"
}
tmux new-session -d -s "$session" -n qwen4 -c "$PWD" "$(run qwen4)"
tmux new-window -d -t "$session:" -n gemma4 -c "$PWD" "$(run gemma4)"

echo "Berjalan di sesi $session. Lihat: tmux attach -t $session"
echo 'Pindah window: Ctrl+B lalu N. Keluar tanpa menghentikan: Ctrl+B lalu D.'
echo 'Log: ragsum/outputs/qwen4_nothink.log dan gemma4_nothink.log'
