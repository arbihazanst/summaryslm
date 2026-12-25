"""Resumable RAGAS evaluation of existing Indonesian summaries."""
import argparse
import asyncio
import csv
from datetime import datetime, timezone
import getpass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
METRICS = ('answer_relevancy', 'faithfulness', 'nv_context_relevance', 'summary_score')
BASE_URL = 'https://llms.deeptalk.id/v1'
JUDGES = {'qwen4': 'qwen4-35b', 'gemma4': 'gemma4-31b'}
EMBEDDING_MODEL = 'embeddinggemma-2'
DEFAULT_INPUTS = tuple(
    HERE.parent / f'sum_{dataset}_by_model_{model}_0_1000_ragas(gpt4.1).csv'
    for dataset in ('indosum', 'liputan6')
    for model in ('gemma3_(1b)', 'qwen3_(1_7b)')
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def load_rows(path):
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames or []
            rows = list(reader)
    elif path.suffix.lower() == '.xlsx':
        import pandas as pd
        frame = pd.read_excel(path, dtype=str, keep_default_na=False)
        columns, rows = list(frame.columns), frame.to_dict('records')
    else:
        raise ValueError(f'Input harus CSV atau XLSX: {path}')
    if len(columns) != len(set(columns)):
        raise ValueError(f'Nama kolom duplikat: {path.name}')
    if not {'paragraphs', 'predicted_summary'}.issubset(columns):
        raise ValueError(f'{path.name}: wajib paragraphs dan predicted_summary')
    if not rows:
        raise ValueError(f'Input kosong: {path.name}')
    for i, row in enumerate(rows):
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f'{path.name}: struktur CSV tidak valid pada baris data {i}')
    return columns, rows


def sample_fields(row, metric):
    # Match the historical notebook, including its reversed context-relevance mapping.
    if metric == 'summary_score':
        return dict(response=row['predicted_summary'], reference_contexts=[row['paragraphs']])
    if metric == 'nv_context_relevance':
        return dict(user_input=row['paragraphs'], retrieved_contexts=[row['predicted_summary']])
    return dict(user_input=row['paragraphs'], response=row['predicted_summary'],
                retrieved_contexts=[row['paragraphs']])


def load_checkpoint(path):
    records = {}
    if not path.exists():
        return records
    raw = path.read_bytes()
    # A killed write can leave only the last JSONL record incomplete.
    if raw and not raw.endswith(b'\n'):
        cutoff = raw.rfind(b'\n') + 1
        with path.open('r+b') as stream:
            stream.truncate(cutoff)
        raw = raw[:cutoff]
    for line in raw.splitlines():
        item = json.loads(line)
        if item['metric'] not in METRICS or item['status'] not in ('ok', 'error'):
            raise ValueError('Checkpoint tidak valid')
        if item['status'] == 'ok' and not math.isfinite(item['score']):
            raise ValueError('Checkpoint berisi skor non-finite')
        records[(item['row_index'], item['metric'])] = item
    return records


def append_record(path, records, item):
    with path.open('a', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    records[(item['row_index'], item['metric'])] = item


def pending(records, index, metric, retry_errors):
    old = records.get((index, metric))
    return old is None or (retry_errors and old['status'] == 'error')


def export_results(folder, columns, rows, records, selected, config):
    extra = [c for c in columns if c not in ('paragraphs', 'predicted_summary')]
    fields = ['row_index', 'paragraphs', 'predicted_summary'] + ['previous_' + c for c in extra]
    for metric in METRICS:
        fields += [metric, metric + '_status', metric + '_error', metric + '_seconds']
    fields += ['runtime_seconds', 'evaluation_status']
    totals = {m: {'values': [], 'failed': 0, 'pending': 0} for m in METRICS}
    completed = 0
    tmp = folder / 'scores.csv.tmp'
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index in selected:
            row = rows[index]
            result = dict(row_index=index, paragraphs=row['paragraphs'], predicted_summary=row['predicted_summary'])
            result.update({'previous_' + c: row[c] for c in extra})
            states, seconds = [], 0.0
            for metric in METRICS:
                item = records.get((index, metric), {})
                state = item.get('status', 'pending')
                result.update({metric: item.get('score'), metric + '_status': state,
                               metric + '_error': item.get('error', ''), metric + '_seconds': item.get('seconds')})
                seconds += item.get('seconds', 0)
                states.append(state)
                if state == 'ok':
                    totals[metric]['values'].append(item['score'])
                else:
                    totals[metric]['failed' if state == 'error' else 'pending'] += 1
            result['runtime_seconds'] = round(seconds, 3)
            result['evaluation_status'] = 'ok' if all(s == 'ok' for s in states) else ('error' if 'error' in states else 'pending')
            completed += result['evaluation_status'] == 'ok'
            writer.writerow(result)
    os.replace(tmp, folder / 'scores.csv')
    summary = {'selected_rows': len(selected), 'successful_rows': completed, 'metrics': {},
               'llm_model': config['llm_model'], 'embedding_model': config['embedding_model']}
    for metric, stats in totals.items():
        values = stats.pop('values')
        summary['metrics'][metric] = dict(mean=sum(values) / len(values) if values else None,
                                          successful=len(values), **stats)
    atomic_json(folder / 'summary.json', summary)
    return summary


def make_metrics(config, api_key):
    import warnings
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import RunConfig
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    # Pin the legacy implementation to preserve the original report's four metrics.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        from ragas.metrics import ResponseRelevancy, Faithfulness, ContextRelevance, SummarizationScore
    run_config = RunConfig(timeout=config['timeout'], max_retries=2, max_workers=config['workers'])
    chat = ChatOpenAI(model=config['llm_model'], base_url=config['base_url'], api_key=api_key,
                      temperature=0, max_tokens=config['max_tokens'], timeout=config['timeout'], max_retries=2)
    embeddings = OpenAIEmbeddings(model=config['embedding_model'], base_url=config['base_url'],
                                  api_key=api_key, check_embedding_ctx_length=False, chunk_size=1,
                                  timeout=config['timeout'], max_retries=2)
    # The server caps n at 2; bypass_n sends strictness=3 as separate requests.
    llm = LangchainLLMWrapper(chat, run_config=run_config, bypass_n=True)
    embed = LangchainEmbeddingsWrapper(embeddings, run_config=run_config)
    metrics = [ResponseRelevancy(llm=llm, embeddings=embed, strictness=3), Faithfulness(llm=llm),
               ContextRelevance(llm=llm), SummarizationScore(llm=llm, length_penalty=True, coeff=0.5)]
    for metric in metrics:
        metric.init(run_config)
    return {m.name: m for m in metrics}


def check_connection(config, api_key):
    from openai import OpenAI
    with OpenAI(base_url=config['base_url'], api_key=api_key, timeout=60, max_retries=0) as client:
        ids = [m.id for m in client.models.list().data]
        if config['llm_model'] not in ids:
            raise ValueError(f'Model {config["llm_model"]} tidak ditemukan di endpoint (tersedia: {ids})')
        result = client.chat.completions.create(model=config['llm_model'], temperature=0,
                    max_tokens=config['max_tokens'],  # thinking tokens count toward max_tokens
                    messages=[{'role': 'user', 'content': 'Return only valid JSON: {"ready": true}'}])
        if result.choices[0].finish_reason != 'stop':
            raise ValueError('Respons preflight model tidak selesai')
        raw = result.choices[0].message.content or ''
        if raw.strip().startswith('```'):
            raw = '\n'.join(raw.strip().splitlines()[1:-1])
        if json.loads(raw).get('ready') is not True:
            raise ValueError('Model gagal preflight JSON')
        result = client.embeddings.create(model=config['embedding_model'],
                    input=['Contoh teks untuk pengujian embedding.'], encoding_format='float')
        vector = result.data[0].embedding
        if not vector or not all(math.isfinite(x) for x in vector) or not any(vector):
            raise ValueError('Vektor embedding tidak valid')
        print(f'PREFLIGHT OK: {config["llm_model"]}; {config["embedding_model"]} ({len(vector)} dimensi)', flush=True)


async def evaluate_file(job, metrics, args, config, secrets):
    from ragas import SingleTurnSample
    path, columns, rows, selected, folder, records = job
    queue = asyncio.Queue()
    for index in selected:
        if any(pending(records, index, m, args.retry_errors) for m in METRICS):
            queue.put_nowait(index)
    count = len(selected) - queue.qsize()
    print(f'{path.name}: {len(selected)} baris dipilih, {count} sudah tersimpan', flush=True)

    async def worker():
        nonlocal count
        while not queue.empty():
            index = queue.get_nowait()
            row = rows[index]
            for name in METRICS:
                if not pending(records, index, name, args.retry_errors):
                    continue
                start = time.monotonic()
                item = dict(row_index=index, metric=name, score=None, status='error', error='')
                try:
                    if not row['paragraphs'].strip() or not row['predicted_summary'].strip():
                        raise ValueError('paragraphs atau predicted_summary kosong')
                    sample = SingleTurnSample(**sample_fields(row, name))
                    score = float(await asyncio.wait_for(metrics[name].single_turn_ascore(sample), config['timeout']))
                    if not math.isfinite(score):
                        raise ValueError('RAGAS menghasilkan NaN/non-finite; skor tidak diganti nol')
                    low = -1.000001 if name == 'answer_relevancy' else -0.000001
                    if not low <= score <= 1.000001:
                        raise ValueError(f'Skor di luar rentang: {score}')
                    item.update(score=score, status='ok')
                except Exception as exc:
                    message = f'{type(exc).__name__}: {exc}'
                    for secret in secrets:
                        if secret:
                            message = message.replace(secret, '[REDACTED]')
                    item['error'] = message[:1500]
                    print(f'ERROR {path.name} row={index} {name}: {item["error"]}', flush=True)
                item['seconds'] = round(time.monotonic() - start, 3)
                item['finished_at'] = datetime.now(timezone.utc).isoformat()
                append_record(folder / 'checkpoint.jsonl', records, item)
            count += 1
            export_results(folder, columns, rows, records, selected, config)
            print(f'PROGRESS {path.name}: {count}/{len(selected)} (row={index})', flush=True)
    try:
        await asyncio.gather(*(worker() for _ in range(args.workers)))
    finally:
        export_results(folder, columns, rows, records, selected, config)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='*', type=Path, help='Default: empat CSV eksperimen')
    parser.add_argument('--judge', choices=JUDGES, required=True, help='Model judge: qwen4 atau gemma4')
    parser.add_argument('--output-dir', type=Path, help='Default: ragsum/outputs/<judge>')
    parser.add_argument('--start', type=int, default=0, help='Indeks baris data, mulai nol')
    parser.add_argument('--limit', type=int, help='Jumlah baris per file; default seluruhnya')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--timeout', type=int, default=300, help='Batas detik per metrik')
    parser.add_argument('--max-tokens', type=int, default=10240, help='Termasuk token thinking')
    parser.add_argument('--dry-run', action='store_true', help='Validasi input offline tanpa menulis output')
    parser.add_argument('--check', action='store_true', help='Uji layanan tanpa evaluasi dataset')
    parser.add_argument('--retry-errors', action='store_true', help='Ulangi hanya metrik gagal dan yang belum selesai')
    args = parser.parse_args()
    if args.start < 0 or (args.limit is not None and args.limit < 1) or min(args.workers, args.timeout, args.max_tokens) < 1:
        parser.error('start >= 0; limit/workers/timeout/max-tokens harus positif')
    args.output_dir = args.output_dir or HERE / 'outputs' / args.judge
    return args


def main():
    args = arguments()
    from dotenv import load_dotenv
    load_dotenv(HERE / '.env', override=False)
    os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    config = dict(protocol='notebook_mapping_v1', ragas_version=importlib.metadata.version('ragas'),
                  base_url=BASE_URL, llm_model=JUDGES[args.judge], embedding_model=EMBEDDING_MODEL,
                  timeout=args.timeout, max_tokens=args.max_tokens, workers=args.workers,
                  temperature=0, answer_relevancy_strictness=3, summary_length_penalty=True, summary_coeff=0.5,
                  context_relevance_temperature=0.1,
                  dependencies={p: importlib.metadata.version(p) for p in ('langchain-openai', 'langchain-core', 'openai')})
    if config['ragas_version'] != '0.4.3':
        raise ValueError('Gunakan ragas==0.4.3 agar protokol metrik konsisten')
    inputs = args.inputs or DEFAULT_INPUTS
    if len({p.stem for p in inputs}) != len(inputs):
        raise ValueError('Nama file input harus unik')
    jobs = []
    for path in inputs:
        path = path.resolve()
        columns, rows = load_rows(path)
        selected = list(range(args.start, min(len(rows), args.start + args.limit) if args.limit else len(rows)))
        if not selected:
            raise ValueError(f'Tidak ada baris terpilih: {path.name}')
        folder = args.output_dir.resolve() / path.stem.replace('_ragas(gpt4.1)', '')
        metadata = dict(config=config, input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), input_path=str(path),
                        total_rows=len(rows), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        fingerprint = digest(metadata)
        if (folder / 'run.json').exists():
            old = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
            if old['fingerprint'] != fingerprint:
                raise ValueError(f'Input/kode/konfigurasi berubah: pilih output-dir baru ({folder})')
        if not args.dry_run and not args.check:
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / 'run.json').exists():
                atomic_json(folder / 'run.json', dict(fingerprint=fingerprint, **metadata))
            records = load_checkpoint(folder / 'checkpoint.jsonl')
        else:
            records = {}
        jobs.append((path, columns, rows, selected, folder, records))
        print(f'INPUT {path.name}: {len(rows)} baris, evaluasi {selected[0]}..{selected[-1]}', flush=True)
    if args.dry_run:
        print('DRY RUN OK; tanpa API dan tanpa output baru.', flush=True)
        return 0
    needs_api = args.check or any(pending(j[5], i, m, args.retry_errors) for j in jobs for i in j[3] for m in METRICS)
    if needs_api:
        api_key = os.getenv('DEEPTALK_API_KEY') or getpass.getpass('DeepTalk API key (tidak disimpan): ')
        if not api_key.strip():
            raise ValueError('API key DeepTalk kosong')
        check_connection(config, api_key)
        if args.check:
            return 0
        metrics = make_metrics(config, api_key)
        async def run():
            for job in jobs:
                await evaluate_file(job, metrics, args, config, [api_key])
        asyncio.run(run())
    summaries = {}
    for path, columns, rows, selected, folder, records in jobs:
        summaries[path.name] = export_results(folder, columns, rows, records, selected, config)
    atomic_json(args.output_dir.resolve() / 'report.json', summaries)
    failed = sum(s['selected_rows'] - s['successful_rows'] for s in summaries.values())
    print(f'SELESAI: {sum(s["selected_rows"] for s in summaries.values())} baris, {failed} belum berhasil penuh', flush=True)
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
