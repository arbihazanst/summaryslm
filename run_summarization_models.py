import argparse
import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from tqdm.auto import tqdm
from openai import OpenAI

MAX_NEW_TOKENS = 180#8192
OUTPUT_TAG = "sealion"
SAVE_EVERY = 25

def configure_ssl_certificates():
    try:
        import certifi
    except ImportError:
        print("Package certifi belum terpasang.")
        return
    cert_path = certifi.where()
    os.environ['SSL_CERT_FILE'] = cert_path
    os.environ['REQUESTS_CA_BUNDLE'] = cert_path

configure_ssl_certificates()
load_dotenv()

BASE_URL = "https://llms.si-lab.org/api"
API_KEY = os.getenv("SILAB_API_KEY", "-")

PROMPT_ABSTRAKTIF = """
Ringkaslah teks berikut dengan hasil ringkasan dalam bahasa yang sama dengan teks aslinya, jangan diterjemahkan ke bahasa lain.
Berikan ringkasan yang singkat dan jelas mengenai ide-ide utama.
Teks boleh diparafrasekan, tetapi hindari menambahkan informasi yang tidak secara eksplisit disebutkan dalam teks asli.
Jangan tambahkan opini atau interpretasi baru.
Buat dalam bentuk paragraf dengan maksimal 80 kata dan minimal 40 kata.
Tidak perlu penjelasan, teks tambahan, atau pemformatan.

Teks:
{ARTICLE_TEXT}
"""

PROMPT_EKSTRAKTIF = """
Ringkaslah teks berikut secara ekstraktif dengan hasil ringkasan dalam bahasa yang sama dengan teks aslinya, jangan diterjemahkan ke bahasa lain.
Sertakan hanya informasi yang secara eksplisit disebutkan dalam teks, tanpa melakukan parafrase.
Gunakan kata-kata yang tepat dari teks, tanpa menambahkan sinonim, opini, atau interpretasi.
Pilih poin-poin yang paling penting dan gabungkan menjadi satu ringkasan yang jelas dan singkat dalam bentuk paragraf dengan maksimal 80 kata dan minimal 40 kata.
Jangan sertakan penjelasan, teks tambahan, atau format apapun.

Teks:
{ARTICLE_TEXT}
"""

DATASETS = {
    "liputan6": {
        "default_file": "sum_liputan6_by_model_gemma3_(1b)_all_data_treshold_0.5.xlsx",
        "file_keyword": "liputan6",
        "prompt": PROMPT_ABSTRAKTIF,
        "task": "abstraktif",
    },
    "indosum": {
        "default_file": "sum_indosum_by_model_gemma3_(1b)_0_1000.xlsx",
        "file_keyword": "indosum",
        "prompt": PROMPT_EKSTRAKTIF,
        "task": "ekstraktif",
    },
}

MODELS = [
    {
        "id": "gpt-oss:120b",
        "loader": "openai",
    },
]

REQUIRED_COLUMNS = ["paragraphs", "summary"]
OUTPUT_COLUMNS = ["paragraphs", "summary", "predicted_summary", "runtime_seconds"]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate abstractive and extractive summarization xlsx outputs "
            "for the configured Hugging Face model."
        )
    )
    parser.add_argument(
        "jumlah_data",
        nargs="?",
        type=int,
        help="Jumlah baris data yang diproses. Kosongkan untuk memproses semua baris data.",
    )
    args = parser.parse_args()
    if args.jumlah_data is not None and args.jumlah_data <= 0:
        parser.error("jumlah_data harus lebih dari 0.")
    return args


def clean_model_name(value):
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9()]+", "_", value)
    return value.strip("_")


def row_label(limit):
    return str(limit) if limit is not None else "all_data"


def output_path(base_dir, dataset_name, model_name, limit):
    filename = (
        f"sum_{dataset_name}_by_model_{model_name}_"
        f"{row_label(limit)}_{OUTPUT_TAG}.xlsx"
    )
    return base_dir / filename


def resolve_source_file(base_dir, dataset_name, config):
    default_path = base_dir / config["default_file"]
    if default_path.exists():
        return default_path

    keyword = config["file_keyword"].lower()
    candidates = []
    for path in sorted(base_dir.glob("*.xlsx")):
        name = path.name.lower()
        if keyword in name and f"_{OUTPUT_TAG}" not in name:
            candidates.append(path)

    if len(candidates) == 1:
        print(f"[{dataset_name}] memakai file input: {candidates[0].name}")
        return candidates[0]

    if candidates:
        candidate_names = "\n".join(f"- {path.name}" for path in candidates)
        raise FileNotFoundError(
            f"Terlalu banyak kandidat file untuk {dataset_name}:\n"
            f"{candidate_names}\n"
            "Sisakan satu file input yang sesuai atau ubah default_file di script."
        )

    raise FileNotFoundError(
        f"File input {dataset_name} tidak ditemukan di {base_dir}.\n"
        f"Nama default yang dicari: {config['default_file']}"
    )


def load_dataset(base_dir, dataset_name, config, limit):
    source_file = resolve_source_file(base_dir, dataset_name, config)
    df = pd.read_excel(source_file)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Kolom wajib tidak ada di {source_file.name}: {missing_columns}"
        )

    df = df.loc[:, REQUIRED_COLUMNS].dropna(subset=["paragraphs"]).copy()
    if limit is not None:
        df = df.head(limit).copy()

    df["paragraphs"] = df["paragraphs"].astype(str).str.strip()
    df["summary"] = df["summary"].fillna("").astype(str).str.strip()
    return df


def build_prompt(prompt_template, paragraph):
    return prompt_template.replace("{ARTICLE_TEXT}", str(paragraph).strip())


def clean_generated_text(text):
    text = text.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    for token in [
        "<bos>",
        "<eos>",
        "<start_of_turn>",
        "<end_of_turn>",
        "<|im_start|>",
        "<|im_end|>",
    ]:
        text = text.replace(token, "")
    text = re.sub(r"^\s*model\s*", "", text).strip()
    return text


def load_client(model_config):
    model_id = model_config["id"]
    loader = model_config["loader"]
    print(f"\nMemuat model dengan API: {model_id}")

    if loader == "openai":
        client = OpenAI(
            base_url=BASE_URL,
            api_key=API_KEY,
        )
        return {"config": model_config, "client": client, "model_id": model_id}

    raise ValueError(f"Loader tidak dikenal: {loader}")


def make_messages(prompt):
    system_text = "Anda adalah sistem peringkas teks berbahasa Indonesia. Keluarkan hanya teks ringkasan final."
    return [
        {"role": "system", "content": system_text},
        {"role": "user", "content": prompt},
    ]


def generate_with_model(bundle, prompt):
    loader = bundle["config"]["loader"]

    if loader == "openai":
        client = bundle["client"]
        model_id = bundle["model_id"]
        messages = make_messages(prompt)
        
        answer = ""
        response = client.chat.completions.create(
            model=model_id,
            messages=messages,
            stream=True,
            temperature=0.0,
            max_tokens=MAX_NEW_TOKENS
        )
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                answer += chunk.choices[0].delta.content
        
        return clean_generated_text(answer)

    raise ValueError(f"Loader tidak dikenal: {loader}")


def summarize_paragraph(bundle, paragraph, prompt_template, retries=2):
    prompt = build_prompt(prompt_template, paragraph)
    last_error = None
    for attempt in range(retries + 1):
        try:
            return generate_with_model(bundle, prompt).strip()
        except Exception as exc:
            last_error = exc
            if attempt == retries:
                raise
            wait_seconds = 2 * (attempt + 1)
            print(f"Retry karena error: {exc}. Tunggu {wait_seconds} detik...")
            time.sleep(wait_seconds)
    raise last_error


def load_existing_results(out_file):
    if not out_file.exists():
        return []

    previous = pd.read_excel(out_file)
    if "predicted_summary" not in previous.columns:
        return []

    if "runtime_seconds" not in previous.columns:
        previous["runtime_seconds"] = None

    return previous[["predicted_summary", "runtime_seconds"]].to_dict("records")


def existing_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def existing_runtime(value):
    if pd.isna(value):
        return None
    return value


def format_output_workbook(out_file):
    workbook = load_workbook(out_file)
    worksheet = workbook.active
    worksheet.title = "summaries"
    worksheet.freeze_panes = "A2"

    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for cell in worksheet[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    for column_letter, width in {"A": 80, "B": 80, "C": 100, "D": 18}.items():
        worksheet.column_dimensions[column_letter].width = width

    for row in worksheet.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    workbook.save(out_file)


def save_output(out_file, df, predictions, runtimes, format_workbook=False):
    output_df = df.iloc[: len(predictions)].copy()
    output_df["predicted_summary"] = predictions
    output_df["runtime_seconds"] = runtimes
    output_df = output_df.loc[:, OUTPUT_COLUMNS]
    output_df.to_excel(out_file, index=False)
    if format_workbook:
        format_output_workbook(out_file)
    return output_df


def run_dataset(base_dir, bundle, model_name, dataset_name, config, limit):
    df = load_dataset(base_dir, dataset_name, config, limit)
    out_file = output_path(base_dir, dataset_name, model_name, limit)
    existing_results = load_existing_results(out_file)
    predictions = []
    runtimes = []
    generated_count = 0
    skipped_count = 0

    completed_rows = sum(
        1
        for item in existing_results[: len(df)]
        if existing_text(item.get("predicted_summary")).strip()
    )
    if completed_rows:
        print(
            f"Melanjutkan {out_file.name}: {completed_rows} baris sudah ada, "
            f"{len(df) - completed_rows} baris tersisa."
        )

    label = f"{model_name} | {dataset_name} | {config['task']}"
    dataset_started_at = time.perf_counter()
    for row_number, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df), desc=label), start=1):
        existing_result = existing_results[row_number - 1] if row_number <= len(existing_results) else {}
        previous_prediction = existing_text(existing_result.get("predicted_summary"))

        if previous_prediction:
            predictions.append(previous_prediction)
            runtimes.append(existing_runtime(existing_result.get("runtime_seconds")))
            skipped_count += 1
        else:
            row_started_at = time.perf_counter()
            predicted_summary = summarize_paragraph(bundle, row["paragraphs"], config["prompt"])
            runtime_seconds = round(time.perf_counter() - row_started_at, 3)
            predictions.append(predicted_summary)
            runtimes.append(runtime_seconds)
            generated_count += 1

        if row_number % SAVE_EVERY == 0:
            save_output(out_file, df, predictions, runtimes)

    output_df = save_output(out_file, df, predictions, runtimes, format_workbook=True)
    dataset_runtime = round(time.perf_counter() - dataset_started_at, 3)
    print(
        f"Selesai: {out_file.name} ({len(output_df)} baris, "
        f"{generated_count} dibuat baru, {skipped_count} dilewati, "
        f"runtime sesi {dataset_runtime} detik)"
    )


def unload_model(bundle):
    del bundle


def main():
    args = parse_args()
    base_dir = Path.cwd()
    limit = args.jumlah_data

    print("Folder kerja:", base_dir)
    print("Jumlah data:", limit if limit is not None else "semua baris data")
    print("MAX_NEW_TOKENS:", MAX_NEW_TOKENS)

    for model_config in MODELS:
        model_name = clean_model_name(model_config["id"].split("/")[-1])
        bundle = load_client(model_config)
        try:
            for dataset_name, dataset_config in DATASETS.items():
                run_dataset(base_dir, bundle, model_name, dataset_name, dataset_config, limit)
        finally:
            unload_model(bundle)


if __name__ == "__main__":
    main()
