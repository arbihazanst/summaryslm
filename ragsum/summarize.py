"""Resumable summaries of the same IndoSum and Liputan6 articles, written by Qwen4 35B or Gemma4 31B."""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import getpass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

import evaluate as app

sys.path.append(str(app.HERE.parent))
import run_summarization_models as original  # the prompts that made the existing summaries

SUMMARIES = app.HERE / 'summaries'
PROMPTS = {'abstraktif': original.PROMPT_ABSTRAKTIF, 'ekstraktif': original.PROMPT_EKSTRAKTIF}
EXTRA = {'chat_template_kwargs': {'enable_thinking': False}}
MAX_CONSECUTIVE_ERRORS = 10
COLUMNS = ('paragraphs', 'summary', 'predicted_summary', 'summarizer_model', 'prompt_style', 'runtime_seconds')


def load_records(path):
    """Read the checkpoint and cut off a last line that a killed run left incomplete."""
    if not path.exists():
        return {}
    raw = path.read_bytes()
    complete = raw[:raw.rfind(b'\n') + 1]
    if complete != raw:
        with path.open('r+b') as stream:
            stream.truncate(len(complete))
    return {item['row_index']: item for item in map(json.loads, complete.splitlines())}


async def summarize(client, config, article):
    response = await client.chat.completions.create(
        model=config['summarizer_model'], temperature=config['temperature'], max_tokens=config['max_tokens'],
        extra_body=config['request_extra'],
        messages=[{'role': 'system', 'content': config['system_prompt']},
                  {'role': 'user', 'content': original.build_prompt(config['prompt'], article)}])
    choice = response.choices[0]
    text = (choice.message.content or '').strip()
    if choice.finish_reason != 'stop':
        raise ValueError(f'Ringkasan tidak selesai: finish_reason={choice.finish_reason}')
    if not text:
        raise ValueError('Ringkasan kosong')
    if any(mark in text for mark in ('<think', '</think>', '<|')):
        raise ValueError('Token thinking/template bocor ke ringkasan')
    return text


async def run_job(name, client, config, rows, selected, checkpoint, records, workers, secret):
    todo = [i for i in selected if records.get(i, {}).get('status') != 'ok']
    print(f'{name}: {len(selected)} artikel dipilih, {len(selected) - len(todo)} sudah tersimpan', flush=True)
    queue, done, errors_in_a_row = iter(todo), len(selected) - len(todo), 0

    async def worker():
        nonlocal done, errors_in_a_row
        for index in queue:
            start = time.monotonic()
            item = dict(row_index=index, status='error', predicted_summary='', error='')
            try:
                item.update(predicted_summary=await summarize(client, config, rows[index]['paragraphs']), status='ok')
                errors_in_a_row = 0
            except Exception as exc:
                errors_in_a_row += 1
                item['error'] = f'{type(exc).__name__}: {exc}'.replace(secret, '[REDACTED]')[:1500]
                print(f'ERROR {name} row={index}: {item["error"]}', flush=True)
            item['seconds'] = round(time.monotonic() - start, 3)
            item['finished_at'] = datetime.now(timezone.utc).isoformat()
            with checkpoint.open('a', encoding='utf-8', newline='\n') as stream:
                stream.write(json.dumps(item, ensure_ascii=False) + '\n')
            records[index] = item
            done += 1
            print(f'PROGRESS {name}: {done}/{len(selected)} (row={index})', flush=True)
            if errors_in_a_row >= MAX_CONSECUTIVE_ERRORS:
                raise RuntimeError(f'{errors_in_a_row} error berturut-turut; periksa server, lalu jalankan lagi')
    await asyncio.gather(*(worker() for _ in range(workers)))


def report(name, rows, records, selected):
    ok = [i for i in selected if records.get(i, {}).get('status') == 'ok']
    texts = [records[i]['predicted_summary'] for i in ok]
    in_range = sum(40 <= len(t.split()) <= 80 for t in texts)
    # RAGAS ContextRelevance returns 0 without asking the judge when the summary is one verbatim piece of the article.
    copied = sum(t in rows[i]['paragraphs'] for i, t in zip(ok, texts))
    print(f'{name}: {len(ok)}/{len(selected)} berhasil; {in_range} sesuai 40-80 kata; '
          f'{copied} salinan utuh satu bagian artikel (context relevance otomatis 0)', flush=True)
    return len(selected) - len(ok)


def write_csv(path, rows, records, config):
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for index, row in enumerate(rows):
            writer.writerow(dict(paragraphs=row['paragraphs'], summary=row['summary'],
                                 predicted_summary=records[index]['predicted_summary'],
                                 summarizer_model=config['summarizer_model'], prompt_style=config['prompt_style'],
                                 runtime_seconds=records[index]['seconds']))
    os.replace(tmp, path)
    print(f'Tersimpan: {path}', flush=True)


async def run(args, jobs, api_key):
    from openai import AsyncOpenAI
    failed = 0
    url = os.getenv('DEEPTALK_BASE_URL') or app.BASE_URL  # run.json keeps the public address
    print(f'API: {url}', flush=True)
    async with AsyncOpenAI(base_url=url, api_key=api_key, timeout=args.timeout, max_retries=2) as client:
        model = app.JUDGES[args.model]
        ids = [m.id for m in (await client.models.list()).data]
        if model not in ids:
            raise ValueError(f'Model {model} tidak ditemukan di endpoint (tersedia: {ids})')
        for stem, config, rows in jobs:
            folder = SUMMARIES / stem
            folder.mkdir(parents=True, exist_ok=True)
            run_file = folder / 'run.json'
            if run_file.exists() and json.loads(run_file.read_text(encoding='utf-8')) != config:
                raise ValueError(f'Input/prompt/konfigurasi berubah; pindahkan hasil lama dulu: {folder}')
            app.atomic_json(run_file, config)
            records = load_records(folder / 'checkpoint.jsonl')
            selected = list(range(len(rows)))[:args.limit]
            await run_job(stem, client, config, rows, selected, folder / 'checkpoint.jsonl', records,
                          args.workers, api_key)
            failed += report(stem, rows, records, selected)
            # The CSV's hash is in the judges' fingerprint, so a partial CSV would block resuming them later.
            if all(records.get(i, {}).get('status') == 'ok' for i in range(len(rows))):
                write_csv(SUMMARIES / f'{stem}.csv', rows, records, config)
            else:
                print(f'{stem}: CSV untuk judge ditulis setelah semua {len(rows)} artikel berhasil', flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=app.JUDGES, required=True, help='Model peringkas')
    parser.add_argument('--dataset', choices=original.DATASETS, help='Default: keduanya')
    parser.add_argument('--prompt', choices=PROMPTS,
                        help='Default: abstraktif untuk Liputan6, ekstraktif untuk IndoSum')
    parser.add_argument('--limit', type=int, help='N artikel pertama per file; default semua')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=300, help='Batas detik per request')
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--dry-run', action='store_true', help='Periksa input tanpa API atau output')
    args = parser.parse_args()
    if min(args.workers, args.timeout, args.max_tokens, 1 if args.limit is None else args.limit) < 1:
        parser.error('limit/workers/timeout/max-tokens harus positif')
    from dotenv import load_dotenv
    if not os.getenv('DEEPTALK_API_KEY'):  # an empty export would hide the key in .env
        os.environ.pop('DEEPTALK_API_KEY', None)
    load_dotenv(app.HERE / '.env', override=False)
    jobs = []
    for dataset in [args.dataset] if args.dataset else original.DATASETS:
        source = app.HERE.parent / original.DATASETS[dataset]['default_file']  # has the reference summaries
        rows = app.load_rows(source)[1]
        for path in app.DEFAULT_INPUTS:
            if dataset in path.name and [r['paragraphs'] for r in app.load_rows(path)[1]] != [r['paragraphs'] for r in rows]:
                raise ValueError(f'Artikel {source.name} berbeda dari {path.name}')
        style = args.prompt or original.DATASETS[dataset]['task']
        stem = f'sum_{dataset}_by_model_{app.JUDGES[args.model].replace("-", "_")}_{style}'
        config = dict(summarizer_model=app.JUDGES[args.model], base_url=app.BASE_URL, prompt_style=style,
                      prompt=PROMPTS[style], system_prompt=original.make_messages('')[0]['content'],
                      temperature=0, max_tokens=args.max_tokens, request_extra=EXTRA, source_file=source.name,
                      source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), total_rows=len(rows),
                      openai_version=importlib.metadata.version('openai'))
        jobs.append((stem, config, rows))
        print(f'INPUT {stem}: {len(rows)} artikel, sama dengan ringkasan yang sudah ada', flush=True)
    if args.dry_run:
        print('DRY RUN OK; tanpa API dan tanpa output baru.', flush=True)
        return 0
    api_key = os.getenv('DEEPTALK_API_KEY') or getpass.getpass('DeepTalk API key (tidak disimpan): ')
    if not api_key.strip():
        raise ValueError('API key DeepTalk kosong')
    failed = asyncio.run(run(args, jobs, api_key))
    print(f'SELESAI: {failed} artikel belum berhasil', flush=True)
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
