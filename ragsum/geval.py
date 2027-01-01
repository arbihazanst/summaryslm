"""Resumable G-Eval (DeepEval SummarizationMetric). Run with ragsum/.venv-geval."""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

import evaluate as app
from self_judge import refuse_self_judging

app.METRICS = ('geval_sum',)  # reuse evaluate.py's checkpoint and export for this one metric
THRESHOLD = 0.5
MAX_TOKENS = 10240


async def measure(row, model):
    from deepeval.metrics import SummarizationMetric
    from deepeval.test_case import LLMTestCase
    # One metric per row: it caches the first article's questions and would reuse them.
    metric = SummarizationMetric(threshold=THRESHOLD, model=model)
    await metric.a_measure(LLMTestCase(input=row['paragraphs'], actual_output=row['predicted_summary']),
                           _show_indicator=False)
    return float(metric.score), metric.reason


async def evaluate_rows(name, rows, selected, checkpoint, records, model, workers, retry_errors, secret):
    queue = [i for i in selected if app.pending(records, i, 'geval_sum', retry_errors)]
    total, done = len(selected), len(selected) - len(queue)
    queue = iter(queue)

    async def worker():
        nonlocal done
        for index in queue:
            start = time.monotonic()
            item = dict(row_index=index, metric='geval_sum', score=None, status='error', error='')
            try:
                score, reason = await measure(rows[index], model)
                if not math.isfinite(score):
                    raise ValueError('Skor non-finite')
                item.update(score=score, status='ok', reason=reason)
            except Exception as exc:
                item['error'] = f'{type(exc).__name__}: {exc}'.replace(secret, '[REDACTED]')[:1500]
                print(f'ERROR {name} row={index}: {item["error"]}', flush=True)
            item['seconds'] = round(time.monotonic() - start, 3)
            item['finished_at'] = datetime.now(timezone.utc).isoformat()
            app.append_record(checkpoint, records, item)
            done += 1
            print(f'PROGRESS {name}: {done}/{total} (row={index})', flush=True)
    await asyncio.gather(*(worker() for _ in range(workers)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='*', type=Path, help='Default: empat CSV eksperimen')
    parser.add_argument('--judge', choices=app.JUDGES, required=True)
    parser.add_argument('--limit', type=int, help='Jumlah baris per file; default seluruhnya')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=900, help='Batas detik per request')
    parser.add_argument('--retry-errors', action='store_true')
    args = parser.parse_args()
    if min(args.workers, args.timeout, 1 if args.limit is None else args.limit) < 1:
        parser.error('limit/workers/timeout harus positif')

    from dotenv import load_dotenv
    if not os.getenv('DEEPTALK_API_KEY'):  # an empty export would hide the key in .env
        os.environ.pop('DEEPTALK_API_KEY', None)
    load_dotenv(app.HERE / '.env', override=False)
    api_key = os.getenv('DEEPTALK_API_KEY')
    if not api_key:
        raise ValueError('DEEPTALK_API_KEY belum diisi di ragsum/.env')
    # Must be set before deepeval is imported; the request timeout below replaces its own short one.
    os.environ.update(DEEPEVAL_TELEMETRY_OPT_OUT='YES', DEEPEVAL_DISABLE_DOTENV='1', DEEPEVAL_DISABLE_TIMEOUTS='1')
    from deepeval.models import LocalModel
    model = LocalModel(model=app.JUDGES[args.judge], base_url=os.getenv('DEEPTALK_BASE_URL') or app.BASE_URL,
                       api_key=api_key, temperature=0, timeout=args.timeout, generation_kwargs={'max_tokens': MAX_TOKENS})
    failed = 0
    for path in args.inputs or app.DEFAULT_INPUTS:
        columns, rows = app.load_rows(path)
        refuse_self_judging(app.JUDGES[args.judge], path, rows)
        selected = list(range(len(rows)))[:args.limit]
        folder = app.HERE / 'outputs' / f'geval_{args.judge}' / path.stem.replace('_ragas(gpt4.1)', '')
        folder.mkdir(parents=True, exist_ok=True)
        config = dict(llm_model=app.JUDGES[args.judge], embedding_model=None, base_url=app.BASE_URL,
                      threshold=THRESHOLD, max_tokens=MAX_TOKENS, temperature=0,
                      deepeval_version=importlib.metadata.version('deepeval'),
                      input_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        run = folder / 'run.json'
        if run.exists() and json.loads(run.read_text(encoding='utf-8')) != config:
            raise ValueError(f'Input/konfigurasi berubah; pindahkan hasil lama dulu: {folder}')
        app.atomic_json(run, config)
        records = app.load_checkpoint(folder / 'checkpoint.jsonl')
        try:
            asyncio.run(evaluate_rows(path.name, rows, selected, folder / 'checkpoint.jsonl', records, model,
                                      args.workers, args.retry_errors, api_key))
        finally:
            summary = app.export_results(folder, columns, rows, records, selected, config)
        failed += summary['selected_rows'] - summary['successful_rows']
    print(f'SELESAI: {failed} baris belum berhasil', flush=True)
    return 2 if failed else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nDihentikan; jalankan perintah sama untuk resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'GAGAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
