"""RAGAS evaluation with GPT-OSS 120B as judge. Same options as evaluate.py, without --judge, plus
--reasoning-effort low|medium|high (default low). Default timeout per metric is 900 seconds."""
import argparse
import re
import sys
import time
import warnings

from openai.resources.chat.completions import AsyncCompletions, Completions

# Built on the wrapper, not on evaluate.py: evaluate.py's hash is in every saved run's fingerprint.
import evaluate_nothink as base

app = base.app
JUDGE, MODEL = 'gptoss', 'gpt-oss-120b-exl3'
# As stated by the server owner; the API does not report these, so a run cannot verify them.
JUDGE_SETUP = dict(quantization='EXL3 2.6bpw-opt-h16', context_length=32768, backend='ExLlamaV3 1.7.6',
                   api_server='TabbyAPI', gateway='LiteLLM 1.113.5', gpu='RTX A6000')
stats = dict(calls=0, reasoning_calls=0, reasoning_chars=0, leaks=0, tokens=0, seconds=0.0, rows=0, started=None)


def final_answer(text):
    """Drop reasoning that the server left in the answer. Context relevance only looks for a digit anywhere
    in the text, so leaked reasoning would become a wrong score instead of an error."""
    if '<|' in text:
        head, marker, answer = text.rpartition('<|channel|>final')
        answer = answer.partition('<|message|>')[2]
    elif re.match(r'\s*analysis', text) and 'assistantfinal' in text:  # same format, special tokens removed
        answer = marker = text.rpartition('assistantfinal')[2]
    elif '</think>' in text:
        answer = marker = text.rpartition('</think>')[2]
    else:
        return text
    stats['leaks'] += 1
    answer = re.sub(r'<\|(return|end)\|>\s*$', '', answer).strip()
    if not marker or not answer or '<|' in answer:
        raise ValueError('Reasoning bocor ke jawaban tanpa jawaban final')
    return answer


def clean(response, started):
    stats['seconds'] += time.monotonic() - started
    stats['tokens'] += response.usage.completion_tokens if response.usage else 0
    for choice in response.choices:
        message = choice.message
        reasoning = getattr(message, 'reasoning_content', None) or getattr(message, 'reasoning', None) or ''
        stats['calls'] += 1
        stats['reasoning_calls'] += bool(reasoning)
        stats['reasoning_chars'] += len(reasoning)
        if choice.finish_reason == 'stop' and message.content:  # other finish reasons already fail in RAGAS
            message.content = final_answer(message.content)
    return response


def append_record(path, records, item):
    """Save as usual, then show the time per finished row; evaluate.py's own log has no times."""
    base_append(path, records, item)
    if all((item['row_index'], m) in records for m in app.METRICS):
        stats['rows'] += 1
        pace = (time.monotonic() - stats['started']) / stats['rows']
        print(f'WAKTU {time.strftime("%H:%M:%S")}: {stats["rows"]} baris di run ini, {pace:.0f} detik per baris; '
              f'1.200 baris = {pace * 1200 / 3600:.1f} jam', flush=True)


def read_effort():
    """Set the effort before base.main(), which copies EXTRA into the requests before it reads the arguments."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--reasoning-effort', choices=('low', 'medium', 'high'), default='low')
    own, rest = parser.parse_known_args()
    # Placed first, so that a --timeout given by the user still wins.
    sys.argv[1:] = ['--judge', JUDGE, '--timeout', '900', *rest]
    base.EXTRA = {'chat_template_kwargs': {'reasoning_effort': own.reasoning_effort}}


def arguments():
    args = base.base_arguments()
    if args.output_dir == app.HERE / 'outputs' / JUDGE:
        effort = base.EXTRA['chat_template_kwargs']['reasoning_effort']
        args.output_dir = args.output_dir.with_name(f'{JUDGE}_{effort}')
    base.check_inputs(args)
    return args


def digest(metadata):
    metadata['config']['judge_setup'] = JUDGE_SETUP
    return base_digest(metadata)


base_digest, base_append = base.digest, app.append_record


def main():
    app.JUDGES = {JUDGE: MODEL}
    read_effort()
    app.append_record = append_record
    stats['started'] = time.monotonic()
    # Raised while adding up token counts from this server; it does not touch the answers.
    warnings.filterwarnings('ignore', message='Unexpected type for token usage')
    base.arguments, base.digest = arguments, digest
    sync_create, async_create = Completions.create, AsyncCompletions.create

    def create(self, *args, **kwargs):
        started = time.monotonic()
        return clean(sync_create(self, *args, **kwargs), started)

    async def acreate(self, *args, **kwargs):
        started = time.monotonic()
        return clean(await async_create(self, *args, **kwargs), started)

    Completions.create, AsyncCompletions.create = create, acreate
    try:
        return base.main()
    finally:
        if stats['calls']:
            print(f'REASONING: ada di {stats["reasoning_calls"]}/{stats["calls"]} jawaban, rata-rata '
                  f'{stats["reasoning_chars"] / stats["calls"]:.0f} karakter; bocor ke jawaban: {stats["leaks"]}',
                  flush=True)
            elapsed = time.monotonic() - stats['started']
            print(f'KECEPATAN: {stats["seconds"] / stats["calls"]:.1f} detik dan {stats["tokens"] / stats["calls"]:.0f} token '
                  f'per jawaban; {stats["tokens"] / elapsed:.0f} token per detik total; '
                  f'rata-rata {stats["seconds"] / elapsed:.1f} permintaan bersamaan', flush=True)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nDihentikan; jalankan perintah sama untuk resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'GAGAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
