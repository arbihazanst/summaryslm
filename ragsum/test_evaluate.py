import asyncio
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import evaluate as app


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_notebook_mapping(self):
        row = dict(paragraphs='Sumber berita', predicted_summary='Ringkasan')
        self.assertEqual(app.sample_fields(row, 'nv_context_relevance'),
                         dict(user_input='Sumber berita', retrieved_contexts=['Ringkasan']))
        self.assertEqual(app.sample_fields(row, 'summary_score'),
                         dict(response='Ringkasan', reference_contexts=['Sumber berita']))
        self.assertEqual(app.sample_fields(row, 'faithfulness')['retrieved_contexts'], ['Sumber berita'])

    def test_missing_column_and_malformed_row(self):
        path = self.folder / 'input.csv'
        path.write_text('paragraphs\ntext\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            app.load_rows(path)
        path.write_text('paragraphs,predicted_summary\ntext,summary,extra\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            app.load_rows(path)

    def test_only_two_columns_and_quoted_newlines(self):
        path = self.folder / 'input.csv'
        original = dict(paragraphs='Berita, dengan koma.\nParagraf kedua.', predicted_summary='Ringkasan.')
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(original))
            writer.writeheader()
            writer.writerow(original)
        columns, rows = app.load_rows(path)
        self.assertEqual(rows, [original])
        summary = app.export_results(self.folder, columns, rows, {}, [0],
                                     dict(llm_model='test', embedding_model='embed'))
        self.assertEqual(summary['metrics']['faithfulness']['pending'], 1)
        with (self.folder / 'scores.csv').open(encoding='utf-8-sig', newline='') as stream:
            result = next(csv.DictReader(stream))
        self.assertEqual(result['paragraphs'], original['paragraphs'])
        self.assertEqual(result['evaluation_status'], 'pending')
        self.assertEqual(result['faithfulness'], '')

    def test_resume_after_partial_write(self):
        path = self.folder / 'checkpoint.jsonl'
        item = dict(row_index=0, metric='faithfulness', status='ok', score=0.0)
        path.write_bytes((json.dumps(item) + '\n{"row_index":').encode())
        records = app.load_checkpoint(path)
        self.assertEqual(records[(0, 'faithfulness')]['score'], 0.0)
        self.assertTrue(path.read_bytes().endswith(b'\n'))
        self.assertFalse(app.pending(records, 0, 'faithfulness', True))

    def test_resume_rejects_changed_input_or_config_before_api(self):
        path = self.folder / 'input.csv'
        original = 'paragraphs,predicted_summary\nBerita,Ringkasan\n'
        path.write_text(original, encoding='utf-8')
        argv = ['evaluate.py', str(path), '--judge', 'qwen4', '--output-dir', str(self.folder / 'output')]
        with patch('dotenv.load_dotenv'), patch.dict(app.os.environ, {}, clear=True), \
                patch.object(app.sys, 'argv', argv), \
                patch.object(app, 'pending', return_value=False), \
                patch.object(app, 'check_connection', side_effect=AssertionError('Unexpected API call')):
            self.assertEqual(app.main(), 2)
            path.write_text(original.replace('Berita', 'Berita berubah'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Input/kode/konfigurasi berubah'):
                app.main()
            path.write_text(original, encoding='utf-8')
            with patch.object(app.sys, 'argv', argv + ['--workers', '3']):
                with self.assertRaisesRegex(ValueError, 'Input/kode/konfigurasi berubah'):
                    app.main()

    def test_corrupt_complete_checkpoint_is_not_silently_discarded(self):
        path = self.folder / 'checkpoint.jsonl'
        path.write_text('{invalid json}\n', encoding='utf-8')
        with self.assertRaises(json.JSONDecodeError):
            app.load_checkpoint(path)
        self.assertEqual(path.read_text(encoding='utf-8'), '{invalid json}\n')

    def test_metric_failure_resume_and_old_scores(self):
        class FakeMetric:
            def __init__(self, value):
                self.value, self.calls = value, 0

            async def single_turn_ascore(self, sample):
                self.calls += 1
                if isinstance(self.value, Exception):
                    raise self.value
                return self.value

        columns = ['paragraphs', 'predicted_summary', 'faithfulness', 'geval']
        rows = [dict(paragraphs='Berita.', predicted_summary='Ringkasan.', faithfulness='0.9', geval='0.8')]
        records = {}
        job = (Path('input.csv'), columns, rows, [0], self.folder, records)
        metrics = {m: FakeMetric(0.5) for m in app.METRICS}
        metrics['faithfulness'].value = ValueError('secret-test failure')
        metrics['summary_score'].value = float('nan')
        config = dict(llm_model='test', embedding_model='embed', timeout=2)
        args = SimpleNamespace(workers=1, retry_errors=False)
        asyncio.run(app.evaluate_file(job, metrics, args, config, ['secret-test']))
        self.assertEqual(records[(0, 'faithfulness')]['score'], None)
        self.assertIn('[REDACTED]', records[(0, 'faithfulness')]['error'])
        self.assertEqual(records[(0, 'summary_score')]['status'], 'error')
        with (self.folder / 'scores.csv').open(encoding='utf-8-sig', newline='') as f:
            result = next(csv.DictReader(f))
        self.assertEqual(result['previous_faithfulness'], '0.9')
        self.assertEqual(result['faithfulness'], '')
        self.assertEqual(result['previous_geval'], '0.8')
        summary = json.loads((self.folder / 'summary.json').read_text())
        self.assertIsNone(summary['metrics']['faithfulness']['mean'])
        records.update(app.load_checkpoint(self.folder / 'checkpoint.jsonl'))
        metrics['faithfulness'].value = 0.0
        metrics['summary_score'].value = 1.0
        args.retry_errors = True
        asyncio.run(app.evaluate_file(job, metrics, args, config, []))
        self.assertEqual(metrics['answer_relevancy'].calls, 1)
        self.assertEqual(metrics['faithfulness'].calls, 2)
        self.assertEqual(records[(0, 'faithfulness')]['score'], 0.0)
        self.assertEqual(json.loads((self.folder / 'summary.json').read_text())['successful_rows'], 1)


if __name__ == '__main__':
    unittest.main()
