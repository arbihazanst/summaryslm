import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evaluate as app

ORIGINAL_METRICS = app.METRICS
import geval
import recap
app.METRICS = ORIGINAL_METRICS  # test_evaluate.py shares this module


def record(metric, score, status='ok'):
    return dict(metric=metric, score=score, status=status, seconds=10)


class RecapTests(unittest.TestCase):
    def test_summary_uses_only_complete_rows(self):
        rows = [dict(rouge1='0.4', rouge2='0.2', rougeL='0.3')] * 3
        ragas = {(i, m): record(m, s) for i, scores in enumerate([(0.5, 0.6, 0.5, 0.4), (0.5, 1.0, 0.5, 0.6)])
                 for m, s in zip(recap.RAGAS_METRICS, scores)}
        ragas.update({(2, m): record(m, 0.0) for m in recap.RAGAS_METRICS})
        ragas[(2, 'faithfulness')] = record('faithfulness', None, 'error')
        grades = {(0, 'geval_sum'): record('geval_sum', 0.5), (1, 'geval_sum'): record('geval_sum', 0.4),
                  (2, 'geval_sum'): record('geval_sum', 1.0)}
        s = recap.summarize(rows, ragas, grades, None)
        self.assertEqual(s['sample'], 2)
        self.assertAlmostEqual(s['f1'], 2 * 0.8 * 0.5 / 1.3)
        self.assertAlmostEqual(s['geval_pass'], 50)
        self.assertAlmostEqual(s['rouge_mean'], 0.3)
        self.assertEqual((s['ragas_seconds'], s['geval_seconds']), (80, 20))
        self.assertEqual(recap.summarize(rows, ragas, {}, 1)['geval_pass'], None)
        self.assertIsNone(recap.summarize(rows, {}, {}, None))

    def test_geval_records_failure_then_retries_only_it(self):
        calls = []

        async def measure(row, model):
            calls.append(row)
            if row == 'bad' and calls.count('bad') == 1:
                raise ValueError('secret-key rusak')
            return 0.7, 'alasan'

        with tempfile.TemporaryDirectory() as temp, patch.object(geval, 'measure', measure), \
                patch.object(app, 'METRICS', ('geval_sum',)):
            path, records = Path(temp) / 'checkpoint.jsonl', {}
            for retry in (False, False, True):
                asyncio.run(geval.evaluate_rows('x', ['good', 'bad'], [0, 1], path, records, None, 2, retry, 'secret-key'))
            self.assertEqual(calls, ['good', 'bad', 'bad'])
            self.assertNotIn('secret-key', path.read_text(encoding='utf-8'))
            self.assertEqual(app.load_checkpoint(path)[(1, 'geval_sum')]['score'], 0.7)


if __name__ == '__main__':
    unittest.main()
