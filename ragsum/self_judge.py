"""Refuse to let a model score summaries it wrote itself."""
import re

# Judge model ID -> text that identifies the same model in a summary file's name or summarizer_model column.
SAME_MODEL = {'qwen4-35b': 'qwen435b', 'gemma4-31b': 'gemma431b', 'gpt-oss-120b-exl3': 'gptoss120b'}


def is_self(judge_model, path, rows):
    names = {row.get('summarizer_model') or '' for row in rows} | {path.stem.partition('_by_model_')[2]}
    return any(SAME_MODEL[judge_model] in re.sub(r'[^a-z0-9]', '', name.lower()) for name in names)


def refuse_self_judging(judge_model, path, rows):
    if is_self(judge_model, path, rows):
        raise ValueError(f'{path.name} dibuat oleh {judge_model} sendiri; pakai judge lain')
