"""Compare judges on the same articles from saved RAGAS checkpoints. Makes no API calls."""
import argparse
from itertools import combinations
import json

import pandas as pd

import evaluate as app
from recap import OUTPUTS, RAGAS_METRICS, mean, read_checkpoint, write
from self_judge import is_self

RUNS = ('gptoss_low', 'qwen4_nothink', 'gemma4_nothink')
GPT41 = 'gpt4.1 (lama)'


def compare(name, path, rows, runs, limit):
    """Score every judge only on rows where all of them succeeded."""
    judged = {}
    for run in runs:
        folder = OUTPUTS / run / name
        if not (folder / 'run.json').exists():
            continue
        if is_self(json.loads((folder / 'run.json').read_text(encoding='utf-8'))['config']['llm_model'], path, rows):
            print(f'DILEWATI {run} {name}: model menilai ringkasannya sendiri')
            continue
        judged[run] = read_checkpoint(folder / 'checkpoint.jsonl')
    wanted = range(len(rows))[:limit]

    def ok(run, i):
        return all(judged[run].get((i, m), {}).get('status') == 'ok' for m in RAGAS_METRICS)

    for run in [r for r in judged if not any(ok(r, i) for i in wanted)]:
        print(f'DILEWATI {run} {name}: belum ada baris yang berhasil')
        del judged[run]
    common = [i for i in wanted if all(ok(run, i) for run in judged)]
    if not judged or not common:
        return [], []
    scores = {run: {m: {i: judged[run][(i, m)]['score'] for i in common} for m in RAGAS_METRICS} for run in judged}
    if 'faithfulness' in rows[0]:
        # Zeros in the GPT-4.1 files are often failed calls (the notebook used fillna(0)), so they count as missing.
        scores[GPT41] = {m: {i: float(rows[i][m]) for i in common if float(rows[i][m] or 0)}
                         for m in RAGAS_METRICS if m in rows[0]}
    table, agreement = [], []
    for run, metrics in scores.items():
        means = {m: mean(list(metrics.get(m, {}).values())) for m in RAGAS_METRICS}
        f, r = means['faithfulness'], means['nv_context_relevance']
        old = run == GPT41
        table.append(dict(data=name.removeprefix('sum_'), judge=run,
                          baris_sama=len(metrics['faithfulness']),
                          baris_gagal=None if old else sum(any(judged[run].get((i, m), {}).get('status') == 'error'
                                                               for m in RAGAS_METRICS) for i in wanted),
                          **means, ragsum_f1=2 * f * r / (f + r) if f and r else None,
                          detik_per_baris=None if old else mean([sum(judged[run][(i, m)]['seconds'] for m in RAGAS_METRICS)
                                                                 for i in common])))
    for a, b in combinations(scores, 2):
        row = dict(data=name.removeprefix('sum_'), judge_a=a, judge_b=b)
        for m in ('faithfulness', 'summary_score', 'answer_relevancy'):  # context relevance is almost always 1
            pair = pd.DataFrame({'a': scores[a].get(m, {}), 'b': scores[b].get(m, {})}).dropna()
            rho = pair['a'].corr(pair['b'], method='spearman') if len(pair) > 2 else float('nan')
            row[f'spearman_{m}'] = None if pd.isna(rho) else float(rho)
        agreement.append(row)
    return table, agreement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='*', default=RUNS, help=f'Folder di ragsum/outputs; default: {" ".join(RUNS)}')
    parser.add_argument('--limit', type=int, help='Hanya N baris pertama per file')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('limit harus positif')
    table, agreement = [], []
    for path in [*app.DEFAULT_INPUTS, *sorted((app.HERE / 'summaries').glob('*.csv'))]:
        found = compare(path.stem.replace('_ragas(gpt4.1)', ''), path, app.load_rows(path)[1], args.runs, args.limit)
        table += found[0]
        agreement += found[1]
    if not table:
        raise SystemExit('Belum ada hasil untuk dibandingkan')
    pd.set_option('display.width', 250, 'display.max_columns', None, 'display.max_colwidth', 60)
    for name, rows in (('perbandingan_judge.csv', table), ('perbandingan_spearman.csv', agreement)):
        if rows:
            print(pd.DataFrame(rows).round(3).to_string(index=False))
            write(name, rows)


if __name__ == '__main__':
    main()
