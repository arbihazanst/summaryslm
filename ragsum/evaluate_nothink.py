"""RAGAS evaluation with judge thinking disabled. Same options as evaluate.py."""
from functools import partialmethod
import sys

from openai.resources.chat.completions import AsyncCompletions, Completions

# Kept outside evaluate.py: its hash is in every fingerprint, so editing it blocks resuming the thinking runs.
import evaluate as app

EXTRA = {'chat_template_kwargs': {'enable_thinking': False}}
base_arguments, base_digest = app.arguments, app.digest


def arguments():
    args = base_arguments()
    if args.output_dir == app.HERE / 'outputs' / args.judge:
        args.output_dir = args.output_dir.with_name(args.judge + '_nothink')
    return args


def digest(metadata):
    # main() saves this same config to run.json, so thinking and no-thinking results cannot share a folder.
    metadata['config']['judge_request_extra'] = EXTRA
    return base_digest(metadata)


def main():
    app.arguments, app.digest = arguments, digest
    for client in (Completions, AsyncCompletions):  # preflight is sync, RAGAS is async
        client.create = partialmethod(client.create, extra_body=EXTRA)
    return app.main()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\nDihentikan; jalankan perintah sama untuk resume.', file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f'GAGAL: {type(exc).__name__}: {exc}', file=sys.stderr)
        sys.exit(1)
