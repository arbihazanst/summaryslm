"""End-to-end runs against a fake DeepTalk server; no real model is called."""
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

import evaluate as app
import evaluate_gptoss as gptoss
import evaluate_nothink as nothink
from self_judge import is_self, refuse_self_judging

HERE = Path(__file__).resolve().parent
ESCAPED = r'{"statements": ["Ma\'ruf Amin hadir."]}'


def judge_answer(prompt):
    if 'Return only valid JSON' in prompt:
        return '{"ready": true}'
    if 'relevance score' in prompt.lower():
        return '1'
    if 'noncommittal' in prompt:
        return '{"question": "Siapa yang hadir?", "noncommittal": 0}'
    if 'verdict' in prompt:
        return '{"statements": [{"statement": "Ma\'ruf Amin hadir.", "reason": "ada", "verdict": 1}]}'
    if 'keyphrases' in prompt and '"questions"' not in prompt:
        return '{"keyphrases": ["Amin"]}'
    if '"answers"' in prompt:
        return '{"answers": ["1"]}'
    if '"questions"' in prompt:
        return '{"questions": ["Apakah Amin hadir?"]}'
    return ESCAPED


class FakeServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(('127.0.0.1', 0), Handler)
        self.requests, self.embeddings, self.leak, self.finish = [], 0, False, 'stop'
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self):
        return f'http://127.0.0.1:{self.server_port}/v1'


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, body):
        body = json.dumps(body).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        ids = ['qwen4-35b', 'gemma4-31b', 'gpt-oss-120b-exl3', 'embeddinggemma-2']
        self.reply(dict(object='list', data=[dict(id=i, object='model', created=0, owned_by='x') for i in ids]))

    def do_POST(self):
        raw = self.rfile.read(int(self.headers['Content-Length']))
        if not raw:  # the client was stopped in the middle of a request
            return
        body = json.loads(raw)
        if self.path.endswith('/embeddings'):
            self.server.embeddings += 1
            n = len(body['input']) if isinstance(body['input'], list) else 1
            return self.reply(dict(object='list', model='e', usage=dict(prompt_tokens=1, total_tokens=1),
                                   data=[dict(object='embedding', index=i, embedding=[1.0, 0.5]) for i in range(n)]))
        self.server.requests.append(body)
        prompt = body['messages'][-1]['content']
        message = dict(role='assistant', content='Ringkasan berita.')
        if body['model'].startswith('gpt-oss'):
            message = dict(role='assistant', content=judge_answer(prompt), reasoning_content='Skor 2? Mungkin 0.')
            if self.server.leak:
                message['content'] = ('<|channel|>analysis<|message|>Skor 2? Mungkin 0.<|end|><|start|>assistant'
                                      f'<|channel|>final<|message|>{message["content"]}<|return|>')
        self.reply(dict(id='x', object='chat.completion', created=0, model=body['model'],
                        usage=dict(prompt_tokens=1, completion_tokens=1, total_tokens=2),
                        choices=[dict(index=0, finish_reason=self.server.finish, message=message)]))


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.server = FakeServer()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def run_script(self, script, *args):
        code = (f'import sys; import {script} as s\n'
                f'from pathlib import Path\nif hasattr(s, "SUMMARIES"): s.SUMMARIES = Path({str(self.folder)!r})\n'
                f'sys.argv[0] = "x"; sys.exit(s.main())')
        env = {**os.environ, 'DEEPTALK_API_KEY': 'x', 'DEEPTALK_BASE_URL': self.server.url,
               'NO_PROXY': '127.0.0.1', 'no_proxy': '127.0.0.1'}
        return subprocess.run([sys.executable, '-c', code, *map(str, args)], cwd=HERE, env=env,
                              capture_output=True, text=True, timeout=120)

    def write_input(self, name='input.csv', **extra):
        path = self.folder / name
        row = dict(paragraphs="Ma'ruf Amin hadir di acara itu.", predicted_summary='Amin hadir.', **extra)
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return path

    def test_gptoss_scores_with_separate_and_leaked_reasoning(self):
        path = self.write_input()
        for leak in (False, True):
            self.server.leak = leak
            out = self.folder / f'out{leak}'
            result = self.run_script('evaluate_gptoss', path, '--output-dir', out)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            scores = {r['metric']: r['score'] for r in
                      map(json.loads, (out / 'input' / 'checkpoint.jsonl').read_text(encoding='utf-8').splitlines())}
            self.assertEqual(scores['faithfulness'], 1.0)
            self.assertEqual(scores['nv_context_relevance'], 0.5)  # the 2 in the reasoning must not count
            self.assertEqual(len(scores), 4)
            self.assertIn('WAKTU', result.stdout)
            self.assertIn('KECEPATAN', result.stdout)
            self.assertEqual(len(self.server.requests), 11 * (1 + leak))  # preflight + 10 calls per row
            self.assertEqual('bocor ke jawaban: 0' in result.stdout, not leak)
        config = json.loads((out / 'input' / 'run.json').read_text(encoding='utf-8'))['config']
        self.assertEqual(config['llm_model'], 'gpt-oss-120b-exl3')
        self.assertEqual(config['timeout'], 900)
        self.assertEqual(config['base_url'], app.BASE_URL)  # the address used must not block a resume
        self.assertGreater(self.server.embeddings, 0)
        self.assertIn('2.6bpw', config['judge_setup']['quantization'])
        self.assertTrue(all(r['chat_template_kwargs'] == {'reasoning_effort': 'low'} for r in self.server.requests))
        # A different effort must not be mixed into the same folder.
        self.assertIn('berubah', self.run_script('evaluate_gptoss', path, '--output-dir', out,
                                                 '--reasoning-effort', 'medium').stderr)

    def test_empty_exported_key_does_not_hide_env_file(self):
        path = self.write_input()
        code = ('import os, sys, dotenv\n'
                'dotenv.load_dotenv = lambda *a, **k: os.environ.setdefault("DEEPTALK_API_KEY", "from-file")\n'
                'import {0} as s; sys.argv[0] = "x"; sys.exit(s.main())')
        env = {**os.environ, 'DEEPTALK_API_KEY': '', 'DEEPTALK_BASE_URL': 'http://127.0.0.1:9/v1', 'NO_PROXY': '127.0.0.1'}
        for script, args in (('evaluate_gptoss', [str(path), '--check']), ('summarize', ['--model', 'qwen4', '--limit', '1'])):
            result = subprocess.run([sys.executable, '-c', code.format(script), *args], cwd=HERE, env=env,
                                    stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
            self.assertIn('API: http://127.0.0.1:9', result.stdout, result.stderr)  # got past the key prompt

    def test_no_thinking_judge_refuses_its_own_summaries(self):
        path = self.write_input(summarizer_model='qwen4-35b')
        result = self.run_script('evaluate_nothink', path, '--judge', 'qwen4', '--output-dir', self.folder / 'out')
        self.assertEqual(result.returncode, 1)
        self.assertIn('pakai judge lain', result.stderr)
        self.assertEqual(self.server.requests, [])

    def test_summaries_resume_and_csv_only_when_complete(self):
        args = ('--model', 'gemma4', '--dataset', 'indosum', '--prompt', 'abstraktif')
        name = 'sum_indosum_by_model_gemma4_31b_abstraktif'
        result = self.run_script('summarize', *args, '--limit', 2)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.server.requests), 2)
        self.assertFalse((self.folder / f'{name}.csv').exists())
        sent = self.server.requests[0]
        self.assertEqual(sent['chat_template_kwargs'], {'enable_thinking': False})
        self.assertIn('Teks boleh diparafrasekan', sent['messages'][1]['content'])
        result = self.run_script('summarize', *args, '--workers', 8)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(self.server.requests), 1009)
        columns, rows = app.load_rows(self.folder / f'{name}.csv')
        self.assertEqual([r['paragraphs'] for r in rows], [r['paragraphs'] for r in app.load_rows(app.DEFAULT_INPUTS[0])[1]])
        self.assertTrue(is_self('gemma4-31b', Path('renamed.csv'), rows))

    def test_default_prompt_matches_the_dataset(self):
        result = self.run_script('summarize', '--model', 'qwen4', '--dry-run')
        names = [line.split()[1].rstrip(':') for line in result.stdout.splitlines() if line.startswith('INPUT')]
        self.assertEqual(names, ['sum_liputan6_by_model_qwen4_35b_abstraktif', 'sum_indosum_by_model_qwen4_35b_ekstraktif'])

    def test_truncated_summaries_are_errors_and_stop_the_run(self):
        self.server.finish = 'length'
        result = self.run_script('summarize', '--model', 'qwen4', '--dataset', 'liputan6', '--prompt', 'ekstraktif')
        self.assertEqual(result.returncode, 1)
        self.assertIn('error berturut-turut', result.stderr)
        self.assertLess(len(self.server.requests), 15)


class UnitTests(unittest.TestCase):
    def test_final_answer(self):
        for leaked in ('<|channel|>analysis<|message|>2<|end|><|start|>assistant<|channel|>final<|message|>0<|return|>',
                       'analysisSkor 2 atau 0assistantfinal0', '<think>2</think>0', '0'):
            self.assertEqual(gptoss.final_answer(leaked), '0')
        self.assertEqual(gptoss.final_answer('{"a": "analysis"}'), '{"a": "analysis"}')
        with self.assertRaises(ValueError):
            gptoss.final_answer('<|channel|>analysis<|message|>Skor 2')

    def test_self_judging_by_name(self):
        rows = [dict(paragraphs='a', predicted_summary='b')]
        with self.assertRaises(ValueError):
            refuse_self_judging('qwen4-35b', Path('sum_indosum_by_model_qwen4_35b_abstraktif.csv'), rows)
        refuse_self_judging('gemma4-31b', Path('sum_indosum_by_model_qwen4_35b_abstraktif.csv'), rows)
        refuse_self_judging('qwen4-35b', Path('sum_indosum_by_model_qwen3_(1_7b)_0_1000.csv'), rows)

    def test_saved_no_thinking_runs_still_resume(self):
        files = [p for j in ('qwen4', 'gemma4') for p in (HERE / 'outputs' / f'{j}_nothink').glob('*/run.json')]
        if not files:
            self.skipTest('no saved runs')
        for path in files:
            run = json.loads(path.read_text(encoding='utf-8'))
            stored = run.pop('fingerprint')
            run['code_sha256'] = app.hashlib.sha256((HERE / 'evaluate.py').read_bytes()).hexdigest()
            self.assertEqual(nothink.digest(run), stored, path)


if __name__ == '__main__':
    unittest.main()
