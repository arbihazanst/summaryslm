import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import json as json_parser
import openai
from openai.resources.chat.completions import AsyncCompletions, Completions

import evaluate as app
import evaluate_nothink as nothink


class NoThinkTests(unittest.TestCase):
    def test_disables_thinking_and_keeps_results_separate(self):
        sent = []

        def reply(request):
            sent.append(json.loads(request.content))
            return httpx.Response(200, json=dict(id='x', object='chat.completion', created=0, model='m', choices=[]))

        def fake_check(config, api_key):
            call = dict(model='m', messages=[])
            http = httpx.MockTransport(reply)
            openai.OpenAI(api_key='x', http_client=httpx.Client(transport=http)).chat.completions.create(**call)
            asyncio.run(openai.AsyncOpenAI(api_key='x', http_client=httpx.AsyncClient(transport=http))
                        .chat.completions.create(**call))
            raise RuntimeError('stop')

        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            path = temp / 'input.csv'
            path.write_text('paragraphs,predicted_summary\nBerita,Ringkasan\n', encoding='utf-8')
            # Patching with the current value makes each one restored after main() replaces it.
            with patch.object(app, 'HERE', temp), patch.object(app, 'arguments', app.arguments), \
                    patch.object(app, 'digest', app.digest), \
                    patch.object(app, 'make_metrics', app.make_metrics), \
                    patch.object(json_parser, 'parse_json_markdown', json_parser.parse_json_markdown), \
                    patch.object(Completions, 'create', Completions.create), \
                    patch.object(AsyncCompletions, 'create', AsyncCompletions.create), \
                    patch('dotenv.load_dotenv'), patch.dict(app.os.environ, {'DEEPTALK_API_KEY': 'x'}), \
                    patch.object(app, 'check_connection', fake_check), \
                    patch.object(app.sys, 'argv', ['x', str(path), '--judge', 'qwen4']):
                with self.assertRaisesRegex(RuntimeError, 'stop'):
                    nothink.main()
            run = json.loads((temp / 'outputs' / 'qwen4_nothink' / 'input' / 'run.json').read_text(encoding='utf-8'))
            self.assertFalse((temp / 'outputs' / 'qwen4').exists())
        self.assertEqual(run['config']['judge_request_extra'], nothink.EXTRA)
        self.assertEqual([s['chat_template_kwargs'] for s in sent], [{'enable_thinking': False}] * 2)

    def test_repairs_only_invalid_apostrophe_escape(self):
        from ragas.metrics._summarization import ExtractedKeyphrases
        from ragas.prompt.pydantic_prompt import RagasOutputParser
        parser = RagasOutputParser(pydantic_object=ExtractedKeyphrases)

        def parse(text):  # retries_left=0: no second LLM call may hide a parse failure
            return asyncio.run(parser.parse_output_string(text, None, None, None, retries_left=0)).keyphrases

        bad = r'''{"keyphrases": ["Ma\'ruf Amin", "Syafi\'i Ma\'arif", "kata \"kutip\"", "C:\\'x"]}'''
        with self.assertRaises(Exception):
            parse(bad)
        with patch.object(json_parser, 'parse_json_markdown', nothink.parse_json):
            self.assertEqual(parse(bad), ["Ma'ruf Amin", "Syafi'i Ma'arif", 'kata "kutip"', "C:\\'x"])
            valid = {'keyphrases': ["Ma'ruf", 'a\nb', "\\'", 'é']}
            self.assertEqual(parse(json.dumps(valid)), valid['keyphrases'])
            with self.assertRaises(OutputParserException):  # other damage must still fail
                parser.parse(r'{"keyphrases": ["Ma\'ruf" "MUI"]}')


if __name__ == '__main__':
    unittest.main()
