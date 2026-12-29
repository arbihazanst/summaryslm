"""Draw charts from the saved no-thinking RAGAS checkpoints. Makes no API calls."""
import csv
from statistics import stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import evaluate as app
from recap import OUTPUTS, RAGAS_METRICS, mean, read_checkpoint, summarize

OUT = app.HERE / 'visualization'
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
DATASETS = {'indosum': 'IndoSum', 'liputan6': 'Liputan6'}
MODELS = {'gemma3_(1b)': ('Gemma3 1B', '#257de0'), 'qwen3_(1_7b)': ('Qwen3 1.7B', '#f47230')}
JUDGES = {'qwen4': 'Qwen4 35B', 'gemma4': 'Gemma4 31B', 'gpt': 'GPT-4.1 (lama)'}
LABELS = {'answer_relevancy': 'Answer relevancy', 'faithfulness': 'Faithfulness',
          'nv_context_relevance': 'Context relevance', 'summary_score': 'Summarization score'}
METRIC_COLORS = dict(zip(RAGAS_METRICS, ('#257de0', '#f47230', '#00b894', '#f2a600')))
ROWS = [(d, j) for d in DATASETS for j in JUDGES]
YPOS = [0, 1, 2, 3.6, 4.6, 5.6]  # gap between the two datasets
YTICKS = [f'{DATASETS[d]} · {JUDGES[j]}' for d, j in ROWS]


def load():
    """Per file, keep only rows where both judges succeeded, so every evaluator is compared on the same rows."""
    scores, table = {}, []
    for path in app.DEFAULT_INPUTS:
        stem = path.stem.replace('_ragas(gpt4.1)', '')
        dataset, model = stem.removeprefix('sum_').removesuffix('_0_1000').split('_by_model_')
        rows = app.load_rows(path)[1]
        records = {j: read_checkpoint(OUTPUTS / f'{j}_nothink' / stem / 'checkpoint.jsonl') for j in ('qwen4', 'gemma4')}
        ok = [i for i in range(len(rows)) if all(r.get((i, m), {}).get('status') == 'ok'
                                                 for r in records.values() for m in RAGAS_METRICS)]
        if not ok:
            raise SystemExit(f'Belum ada hasil tanpa thinking: {stem}')
        records['gpt'] = {(i, m): dict(status='ok', score=float(rows[i][m]), seconds=0)
                          for i in ok for m in RAGAS_METRICS if m in rows[i]}
        for judge, found in records.items():
            for m in RAGAS_METRICS:
                if (ok[0], m) in found:
                    scores[dataset, model, judge, m] = [found[(i, m)] for i in ok]
            means = {m: mean([x['score'] for x in scores[dataset, model, judge, m]])
                     for m in RAGAS_METRICS if (dataset, model, judge, m) in scores}
            row = dict(evaluator=JUDGES[judge], dataset=DATASETS[dataset], summarizer=MODELS[model][0], sample=len(ok),
                       **{m: means.get(m) for m in RAGAS_METRICS})
            if judge == 'gpt':
                f, c = means['faithfulness'], means['nv_context_relevance']
                row.update(ragsum_f1=2 * f * c / (f + c), seconds_per_row=None)
            else:
                s = summarize(rows, {k: v for k, v in found.items() if k[0] in set(ok)}, {}, None)
                row.update(ragsum_f1=s['f1'], seconds_per_row=s['ragas_seconds'] / len(ok))
            table.append(row)
    return scores, table


def style(ax, grid='x'):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)


def save(fig, name, title, note, legend=None):
    height = fig.get_figheight()
    fig.suptitle(title, x=.015, y=1 - .12 / height, ha='left', va='top', fontsize=14, fontweight='bold', color=INK)
    fig.text(.015, .12 / height, note, fontsize=9, color=MUTED, va='bottom')
    if legend:
        fig.legend(*legend, loc='upper left', bbox_to_anchor=(.008, 1 - .42 / height), ncols=4, frameon=False,
                   labelcolor=INK)
    fig.tight_layout(rect=(0, .6 / height, 1, 1 - .8 / height))
    fig.savefig(OUT / name, dpi=160, facecolor='white')
    plt.close(fig)
    print(f'Tersimpan: {OUT / name}')


def draw_means(scores):
    fig, axes = plt.subplots(1, 4, figsize=(14, 5.4), sharex=True, sharey=True)
    for ax, m in zip(axes, RAGAS_METRICS):
        style(ax)
        for (d, j), y in zip(ROWS, YPOS):
            for k, (model, (label, color)) in enumerate(MODELS.items()):
                values = [x['score'] for x in scores.get((d, model, j, m), [])]
                if not values:
                    if k == 0:
                        ax.text(.43, y, 'tidak ada data', va='center', fontsize=8, color=MUTED)
                    continue
                avg, half = mean(values), 1.96 * stdev(values) / len(values) ** .5
                y0 = y + (-.17, .17)[k]
                ax.errorbar(avg, y0, xerr=half, fmt='o', ms=8, color=color, elinewidth=2,
                            label=label if y == 0 else None)
                right = avg < .9
                ax.text(avg + (half + .02) * (1 if right else -1), y0, f'{avg:.3f}', va='center',
                        ha='left' if right else 'right', fontsize=8.5, color=INK)
        ax.set_title(LABELS[m], loc='left', fontsize=11, color=INK)
        ax.set_xlim(.4, 1.02)
    axes[0].set_yticks(YPOS, YTICKS)
    axes[0].invert_yaxis()
    save(fig, '1_skor_rata_rata.png', 'Skor rata-rata per metrik',
         'Garis = interval kepercayaan 95%. Sumbu mulai dari 0,4. Semua evaluator menilai baris yang sama. '
         'Judge Qwen4/Gemma4 tanpa thinking.', axes[1].get_legend_handles_labels())


def draw_f1(table):
    fig, ax = plt.subplots(figsize=(9, 5.4))
    style(ax)
    for k, (label, color) in enumerate(MODELS.values()):
        values = [next(r['ragsum_f1'] for r in table if (r['dataset'], r['evaluator'], r['summarizer'])
                       == (DATASETS[d], JUDGES[j], label)) for d, j in ROWS]
        ys = [y + (-.19, .19)[k] for y in YPOS]
        ax.barh(ys, values, height=.34, color=color, label=label)
        for y, v in zip(ys, values):
            ax.text(v + .01, y, f'{v:.3f}', va='center', fontsize=9, color=INK)
    ax.set_yticks(YPOS, YTICKS)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    save(fig, '2_ragsum_f1.png', 'RAGSUM F1', 'Harmonic mean dari rata-rata faithfulness dan rata-rata context relevance.',
         ax.get_legend_handles_labels())


def draw_distribution(scores):
    metrics = ('answer_relevancy', 'faithfulness', 'summary_score')
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4), sharey=True)
    for ax, m in zip(axes, metrics):
        style(ax)
        for (d, j), y in zip(ROWS, YPOS):
            for k, (model, (label, color)) in enumerate(MODELS.items()):
                if (d, model, j, m) in scores:
                    box = ax.boxplot([[x['score'] for x in scores[d, model, j, m]]], positions=[y + (-.19, .19)[k]],
                                     orientation='horizontal', widths=.32, patch_artist=True, manage_ticks=False,
                                     boxprops=dict(facecolor=color, edgecolor=color),
                                     whiskerprops=dict(color=color, linewidth=1.5), capprops=dict(visible=False),
                                     medianprops=dict(color=INK, linewidth=2),
                                     flierprops=dict(marker='o', ms=3, mfc=color, mec='none', alpha=.4))
                    box['boxes'][0].set_label(label if y == 0 else None)
                elif k == 0:
                    ax.text(.02, y, 'tidak ada data', va='center', fontsize=8, color=MUTED)
        ax.set_title(LABELS[m], loc='left', fontsize=11, color=INK)
    axes[0].set_yticks(YPOS, YTICKS)
    axes[0].invert_yaxis()
    save(fig, '3_distribusi_skor.png', 'Sebaran skor per baris',
         'Kotak = 50% data di tengah, garis hitam = median, titik = pencilan. '
         'Context relevance tidak digambar karena hampir semua barisnya bernilai 1.',
         axes[1].get_legend_handles_labels())


def draw_runtime(scores):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    style(ax)
    bars = [(d, model, j) for j in ('qwen4', 'gemma4') for d in DATASETS for model in MODELS]
    ypos = [0, 1, 2, 3, 4.6, 5.6, 6.6, 7.6]
    left = [0] * len(bars)
    for m in RAGAS_METRICS:
        width = [mean([x['seconds'] for x in scores[(*b, m)]]) for b in bars]
        ax.barh(ypos, width, left=left, height=.62, color=METRIC_COLORS[m], edgecolor='white', linewidth=1.5,
                label=LABELS[m])
        left = [a + b for a, b in zip(left, width)]
    for y, total in zip(ypos, left):
        ax.text(total + 1, y, f'{total:.0f} dtk', va='center', fontsize=9, color=INK)
    ax.set_yticks(ypos, [f'{JUDGES[j]} · {DATASETS[d]} · {MODELS[model][0]}' for d, model, j in bars])
    ax.invert_yaxis()
    ax.set_xlabel('Detik per baris (jumlah 4 metrik)', color=MUTED)
    save(fig, '4_waktu_evaluasi.png', 'Waktu evaluasi per baris',
         'Jumlah durasi metrik, bukan wall time; dengan 2 worker waktu sebenarnya sekitar setengahnya.',
         ax.get_legend_handles_labels())


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Segoe UI', 'DejaVu Sans'], 'font.size': 10})
    scores, table = load()
    draw_means(scores)
    draw_f1(table)
    draw_distribution(scores)
    draw_runtime(scores)
    with (OUT / 'ringkasan.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in table)


if __name__ == '__main__':
    main()
