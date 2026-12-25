"""Build the two report tables from saved RAGAS and G-Eval checkpoints. Makes no API calls."""
import argparse
import csv
import json

import evaluate as app
from geval import THRESHOLD

OUTPUTS = app.HERE / 'outputs'
RAGAS_DIRS = {'qwen4': 'qwen4', 'gemma4': 'gemma4_t900'}
RAGAS_METRICS = ('answer_relevancy', 'faithfulness', 'nv_context_relevance', 'summary_score')


def read_checkpoint(path):
    # Read-only, unlike app.load_checkpoint, which may truncate a file that a live run is writing.
    records = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines(keepends=True):
            if line.endswith('\n'):
                item = json.loads(line)
                records[(item['row_index'], item['metric'])] = item
    return records


def mean(values):
    return sum(values) / len(values) if values else None


def summarize(rows, ragas, geval, limit):
    """Use only rows where every RAGAS metric succeeded, so all columns describe the same sample."""
    ok = [i for i in range(len(rows))[:limit]
          if all(ragas.get((i, m), {}).get('status') == 'ok' for m in RAGAS_METRICS)]
    if not ok:
        return None
    score = {m: mean([ragas[(i, m)]['score'] for i in ok]) for m in RAGAS_METRICS}
    faith, relevance = score['faithfulness'], score['nv_context_relevance']
    graded = [geval[(i, 'geval_sum')] for i in ok if geval.get((i, 'geval_sum'), {}).get('status') == 'ok']
    rouge = [mean([float(rows[i][c]) for i in ok]) for c in ('rouge1', 'rouge2', 'rougeL')]
    return dict(sample=len(ok), faithfulness=faith, relevance=relevance, summary=score['summary_score'],
                f1=2 * faith * relevance / (faith + relevance) if faith + relevance else 0.0,
                geval_sample=len(graded), geval_mean=mean([g['score'] for g in graded]),
                geval_pass=100 * mean([g['score'] >= THRESHOLD for g in graded]) if graded else None,
                geval_seconds=sum(g['seconds'] for g in graded) if graded else None,
                rouge=rouge, rouge_mean=mean(rouge),
                ragas_seconds=sum(ragas[(i, m)]['seconds'] for i in ok for m in RAGAS_METRICS))


def write(name, table):
    table = [{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()} for row in table]
    path = OUTPUTS / name
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(f'Tersimpan: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, help='Hanya N baris pertama, agar kedua evaluator memakai sampel sama')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('limit harus positif')
    first, second = [], []
    for judge, ragas_dir in RAGAS_DIRS.items():
        for path in app.DEFAULT_INPUTS:
            stem = path.stem.replace('_ragas(gpt4.1)', '')
            rows = app.load_rows(path)[1]
            s = summarize(rows, read_checkpoint(OUTPUTS / ragas_dir / stem / 'checkpoint.jsonl'),
                          read_checkpoint(OUTPUTS / f'geval_{judge}' / stem / 'checkpoint.jsonl'), args.limit)
            data = stem.removeprefix('sum_').removesuffix('_0_1000')
            if s is None:
                print(f'PERINGATAN {judge} {data}: belum ada hasil RAGAS, dilewati')
                continue
            expected = min(len(rows), args.limit or len(rows))
            if s['sample'] < expected or s['geval_sample'] < s['sample']:
                print(f'PERINGATAN {judge} {data}: RAGAS {s["sample"]}/{expected} baris, '
                      f'G-Eval {s["geval_sample"]}/{s["sample"]}')
            # Prompts used to generate the summaries: see DATASETS in run_summarization_models.py.
            kind = 'ekstraktif' if 'indosum' in stem else 'abstraktif'
            r1, r2, rl = s['rouge']
            model = app.JUDGES[judge]
            first.append({'Evaluator': model, 'Data': data, 'type': kind, 'Faithfulness': s['faithfulness'],
                          'Context Relevance': s['relevance'], 'Summarization Score': s['summary'],
                          'Geval_Sum(%)': s['geval_pass'], 'Rouge 1': r1, 'Rouge 2': r2, 'Rouge L': rl,
                          'Rouge Mean': s['rouge_mean'], 'Ragas Runtime Total(Detik)': s['ragas_seconds'],
                          'Geval Sum Runtime(detik)': s['geval_seconds']})
            second.append({'Evaluator': model, 'Data': data, 'sample': s['sample'], 'type': kind,
                           'RAGSUM_faithfulness': s['faithfulness'], 'RAGSUM_relevance': s['relevance'],
                           'RAGSUM_F1 (harmonic mean)': s['f1'], 'RAGAS_Summarization': s['summary'],
                           'Geval_Summarization': s['geval_mean'], 'Rouge1': r1, 'Rouge2': r2, 'RougeL': rl,
                           'Ragas Runtime Total': s['ragas_seconds'], 'Geval Sum Runtime': s['geval_seconds']})
    if not first:
        raise SystemExit('Belum ada hasil untuk direkap')
    write('rekap_tabel1.csv', first)
    write('rekap_tabel2.csv', second)


if __name__ == '__main__':
    main()
