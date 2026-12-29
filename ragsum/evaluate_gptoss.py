"""RAGAS evaluation with GPT-OSS 120B as judge. Same options as evaluate.py, without --judge, plus
--reasoning-effort low|medium|high (default low). Default timeout per metric is 900 seconds."""
import argparse
import re
import sys

from openai.resources.chat.completions import AsyncCompletions, Completions

# Built on the wrapper, not on evaluate.py: evaluate.py's hash is in every saved run's fingerprint.
import evaluate_nothink as base

app = base.app
JUDGE, MODEL = 'gptoss', 'gpt-oss-120b-exl3'
# As stated by the server owner; the API does not report these, so a run cannot verify them.
JUDGE_SETUP = dict(quantization='EXL3 2.6bpw-opt-h16', context_length=32768, backend='ExLlamaV3 1.7.6',
                   api_server='TabbyAPI', gateway='LiteLLM 1.113.5', gpu='RTX A6000')
stats = dict(calls=0, reasoning_calls=0, reasoning_chars=0, leaks=0)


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


def clean(response):
    for choice in response.choices:
        message = choice.message
        reasoning = getattr(message, 'reasoning_content', None) or getattr(message, 'reasoning', None) or ''
        stats['calls'] += 1
        stats['reasoning_calls'] += bool(reasoning)
        stats['reasoning_chars'] += len(reasoning)
        if choice.finish_reason == 'stop' and message.content:  # other finish reasons already fail in RAGAS
            message.content = final_answer(message.content)
    return response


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


base_digest = base.digest


def main():
    app.JUDGES = {JUDGE: MODEL}
    read_effort()
    base.arguments, base.digest = arguments, digest
    sync_create, async_create = Completions.create, AsyncCompletions.create

    def create(self, *args, **kwargs):
        return clean(sync_create(self, *args, **kwargs))

    async def acreate(self, *args, **kwargs):
        return clean(await async_create(self, *args, **kwargs))

    Completions.create, AsyncCompletions.create = create, acreate
    try:
        return base.main()
    finally:
        if stats['calls']:
            print(f'REASONING: ada di {stats["reasoning_calls"]}/{stats["calls"]} jawaban, rata-rata '
                  f'{stats["reasoning_chars"] / stats["calls"]:.0f} karakter; bocor ke jawaban: {stats["leaks"]}',
                  flush=True)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nDihentikan; jalankan perintah sama untuk resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'GAGAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
