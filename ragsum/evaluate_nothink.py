"""RAGAS evaluation with judge thinking disabled. Same options as evaluate.py."""
from functools import partialmethod
import json
import os
import re
import sys

from langchain_core.output_parsers import json as json_parser
from openai.resources.chat.completions import AsyncCompletions, Completions

# Kept outside evaluate.py: its hash is in every fingerprint, so editing it blocks resuming the thinking runs.
import evaluate as app
from self_judge import refuse_self_judging

EXTRA = {'chat_template_kwargs': {'enable_thinking': False}}
base_arguments, base_digest = app.arguments, app.digest
base_parse = json_parser.parse_json_markdown


def check_inputs(args):
    for path in args.inputs:
        refuse_self_judging(app.JUDGES[args.judge], path, app.load_rows(path)[1])


def arguments():
    args = base_arguments()
    check_inputs(args)
    if args.output_dir == app.HERE / 'outputs' / args.judge:
        args.output_dir = args.output_dir.with_name(args.judge + '_nothink')
    return args


def digest(metadata):
    # main() saves this same config to run.json, so thinking and no-thinking results cannot share a folder.
    metadata['config']['judge_request_extra'] = EXTRA
    return base_digest(metadata)


def at_api_url(function):
    """Connect to DEEPTALK_BASE_URL if it is set. run.json keeps the public address, so saved runs still resume."""
    def call(config, api_key):
        url = os.getenv('DEEPTALK_BASE_URL') or config['base_url']
        print(f'API: {url}', flush=True)
        return function({**config, 'base_url': url}, api_key)
    return call


def parse_json(text, **kwargs):
    """Parse judge output; only if it is invalid, read the illegal escape \\' (Ma\\'ruf) as a plain apostrophe."""
    try:
        return base_parse(text, **kwargs)
    except json.JSONDecodeError:
        # Consume escapes in pairs so that \\\\' (escaped backslash, then apostrophe) stays as it is.
        fixed = re.sub(r'\\(.)', lambda m: "'" if m[1] == "'" else m[0], text, flags=re.DOTALL)
        if fixed == text:
            raise
        return base_parse(fixed, **kwargs)


def main():
    if not os.getenv('DEEPTALK_API_KEY'):  # an empty export would hide the key in .env
        os.environ.pop('DEEPTALK_API_KEY', None)
    app.arguments, app.digest = arguments, digest
    app.check_connection, app.make_metrics = at_api_url(app.check_connection), at_api_url(app.make_metrics)
    json_parser.parse_json_markdown = parse_json  # looked up here by the parser RAGAS uses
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
