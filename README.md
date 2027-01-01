# RAGSum — Beyond ROUGE

Research code and experimental artifacts accompanying the manuscript **Beyond ROUGE: RAGSum as Evaluation Metric for Abstractive and Extractive Summarization** by Salhazan Nasution, Ridi Ferdiana, and Rudy Hartanto.

RAGSum (Relevance, Accuracy, and Groundedness) is a reference-free, LLM-as-a-judge metric for text summarization. It evaluates the generated summary against its source article rather than against the wording of a human-written reference. This repository contains the Indonesian summarization experiments, metric implementations, saved evaluation results, and supplementary model comparisons.

**Reproducibility branch:** [`results/qwen4-nothink`](https://github.com/arbihazanst/summaryslm/tree/results/qwen4-nothink) contains the GPT-OSS 120B evaluation workflow and the newer Qwen4/Gemma4 summarization experiments. The [detailed evaluation guide](https://github.com/arbihazanst/summaryslm/blob/results/qwen4-nothink/ragsum/README.md) describes the command-line tools and checkpoint format.

## 1. What RAGSum measures

A summarizer generates a summary from a source article. The same output can be evaluated in two different ways:

| Evaluation | Compared against | What is measured |
| --- | --- | --- |
| ROUGE-1, ROUGE-2, ROUGE-L | Human reference summary | Lexical overlap |
| RAGSum Faithfulness | Source article | Proportion of summary statements supported by the source |
| RAGSum Relevance | Source article | Whether the summary is pertinent to the source |
| RAGSum-F1 | Faithfulness and Relevance | Harmonic mean of the two components |
| RAGAS summarization score | Source article | Question-answering-based coverage and conciseness |

The two RAGSum components use the RAGAS implementations of Faithfulness and Context Relevance. Context Relevance is adapted by treating the source article as the input and the generated summary as the retrieved context. Its two prompt ratings are normalized to the interval [0, 1] and averaged.

For each individual summary $i$:

$$
\mathrm{RAGSum\mbox{-}F1}_i =
\begin{cases}
\dfrac{2F_iR_i}{F_i+R_i}, & F_i+R_i>0, \\
0, & F_i+R_i=0.
\end{cases}
$$

Here, $F_i$ is Faithfulness and $R_i$ is Relevance. The paper reports the arithmetic mean of the **individual** RAGSum-F1 scores, not the harmonic mean of the two dataset-level component means.

RAGSum uses no human reference summary. It measures factual support and topical relevance; it does not independently measure completeness, fluency, or overall summary quality. A concise but incomplete summary can score highly.

## 2. Experimental design in the manuscript

The main study examines two Indonesian news summarization datasets:

| Dataset | Articles | Reference style | Requested summary style |
| --- | ---: | --- | --- |
| IndoSum (Kurniawan and Louvan, 2018) | 1,009 | Predominantly extractive | Extractive |
| Liputan6 (Koto et al., 2020) | 1,009 | Abstractive | Abstractive |

The study generates one summary per article with **Qwen3-1.7B** and **Gemma3-1B**. Both prompts request one Indonesian paragraph of 40–80 words, with no unsupported information. The extractive prompt additionally asks the model to retain exact source wording.

The four model–dataset configurations produce 4,036 outputs. Three Gemma3-1B outputs contain only generation error messages, leaving **4,033 valid summaries** in the main analysis. Although IndoSum uses an extractive prompt and Liputan6 uses an abstractive prompt, both models often paraphrase. Dataset and requested style therefore vary together; differences cannot be attributed causally to summary style alone.

### LLM judges

| Model | Role in the manuscript | Scope |
| --- | --- | --- |
| GPT-OSS 120B | Main reference-free judge | Full evaluation set |
| GPT-4.1 | Robustness check (historical Azure OpenAI runs) | Full evaluation set |
| Qwen4-35B | Additional robustness judge, thinking disabled | First 300 articles per dataset |
| Gemma4-31B | Additional robustness judge, thinking disabled | First 300 articles per dataset |

The main judge uses a self-hosted GPT-OSS 120B model with EXL3 approximately 2.6-bit quantization and low reasoning effort. The newer workflows pin RAGAS 0.4.3 and record the API model identifier, evaluation settings, input hash, and software versions. Historical GPT-4.1 settings are not fully recorded. Failed historical GPT-4.1 calls were represented by zeros, which cannot reliably be distinguished from valid zeros; the manuscript excludes those scores for judge comparisons. For newer judges, failures are recorded separately, and valid zeros are retained.

The common four-judge comparison uses 1,169 valid summaries with comparable scores. The paper also uses paired model comparisons, Wilcoxon signed-rank tests, bootstrap confidence intervals, and Spearman correlations.

## 3. Main experimental results

Mean scores reported in the manuscript (GPT-OSS 120B as judge for RAGAS and RAGSum):

| Summarizer | Dataset | Valid summaries | ROUGE-L | RAGAS summary score | Faithfulness | Relevance | RAGSum-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-1.7B | IndoSum | 1,009 | 0.2929 | 0.5795 | 0.8954 | 0.9965 | 0.9360 |
| Gemma3-1B | IndoSum | 1,008 | 0.3096 | 0.5302 | 0.8543 | 0.9891 | 0.9066 |
| Qwen3-1.7B | Liputan6 | 1,009 | 0.2342 | 0.5239 | 0.9025 | 0.9995 | 0.9430 |
| Gemma3-1B | Liputan6 | 1,007 | 0.2037 | 0.4857 | 0.8658 | 0.9960 | 0.9179 |

Key observations and limitations:

- ROUGE-L changes by approximately 0.06–0.11 between datasets, while the RAGSum-F1 means differ by approximately 0.01.
- All four judges rank Qwen3-1.7B above Gemma3-1B by mean RAGSum-F1 on both datasets, although some paired confidence intervals include zero. Agreement on individual summaries is only moderate (Spearman 0.50–0.67 in the common comparison).
- Relevance is maximal for 98.9% of the valid summaries, so RAGSum-F1 mainly reflects Faithfulness in this experiment.
- Three annotators rated 84 summaries; 82 aligned summaries were used in the metric correlation analysis. RAGSum-F1 with GPT-OSS 120B has Spearman correlation 0.43 with the average human rating (95% bootstrap CI: 0.25–0.59). The human ratings favor Gemma3-1B, unlike the automatic ranking, and ordinal Krippendorff's alpha is low (0.15 for Faithfulness and 0.05 for Relevance).
- These results support RAGSum as a complementary factual-support check, not as a validated substitute for human judgment or a universal measure of summary quality.

## 4. Repository layout

The following is the organization of the reproducibility branch. The default branch retains the earlier evaluation workflow.

| Path | Purpose |
| --- | --- |
| `Ragas_Sum_GPT_Report.ipynb` | Historical reference-based and reference-free evaluation notebook |
| `DeepEval_Summarization.ipynb` | Historical DeepEval summarization experiments |
| `sum_*_ragas(gpt4.1).csv` | Four original Gemma3/Qwen3 inputs and previously recorded GPT-4.1/ROUGE results |
| `ragsum/evaluate.py` | Resumable RAGAS evaluation core |
| `ragsum/evaluate_gptoss.py` | GPT-OSS 120B judge; supports configurable reasoning effort |
| `ragsum/evaluate_nothink.py` | Qwen4/Gemma4 judge with thinking disabled |
| `ragsum/summarize.py` | Additional summarization generation workflows for Qwen4 and Gemma4 |
| `ragsum/compare_judges.py` | Offline comparison of saved judge results |
| `ragsum/recap.py` | Legacy aggregate RAGAS/G-Eval report generation |
| `ragsum/geval.py` | Supplementary DeepEval evaluation workflow |
| `ragsum/outputs/gptoss_low/` | Main GPT-OSS checkpoints and additional large-model evaluations |
| `ragsum/outputs/{qwen4,gemma4}_nothink/` | No-thinking judge robustness checkpoints |
| `ragsum/summaries/` | Additional Qwen4/Gemma4 generated summaries and generation checkpoints |
| `run_summarization_models.py`, `Sea_Lion_Model.ipynb` | Supplementary generation experiments; not the primary manuscript comparison |

The historical and supplementary notebooks/scripts are retained as research artifacts. Not every exploratory run or legacy aggregate table represents the final paper protocol.

## 5. Reproduce the evaluation

### Install

Use Python 3.10 or newer. Clone the branch containing the current GPT-OSS workflow:

```bash
git clone --branch results/qwen4-nothink https://github.com/arbihazanst/summaryslm.git
cd summaryslm
python3 -m venv ragsum/.venv
source ragsum/.venv/bin/activate
python -m pip install -r ragsum/requirements.txt
```

### Configure the judge service locally

The runners expect an authorized OpenAI-compatible API with the configured model aliases (for the main evaluation, `gpt-oss-120b-exl3` and `embeddinggemma-2`). Access to the authors' service is not granted by cloning the repository.

Set `DEEPTALK_API_KEY` using your local environment or a private `ragsum/.env` file. Set the optional `DEEPTALK_BASE_URL` to your authorized service endpoint when using the GPT-OSS or no-thinking wrappers. Keep credentials outside Git; do not commit a populated `.env`.

### Main GPT-OSS evaluation

From the repository root:

```bash
# Validate inputs and configuration without API calls or new results
python ragsum/evaluate_gptoss.py --dry-run \
  --output-dir ragsum/outputs/reproduction_gptoss_low

# Check the judge and embedding service
python ragsum/evaluate_gptoss.py --check \
  --output-dir ragsum/outputs/reproduction_gptoss_low

# Pilot: three rows from each of the four original input CSVs
python ragsum/evaluate_gptoss.py --reasoning-effort low \
  --workers 2 --timeout 900 --max-tokens 10240 --limit 3 \
  --output-dir ragsum/outputs/reproduction_gptoss_low

# Full run; reuse the pilot, retry only failed/missing metrics
python ragsum/evaluate_gptoss.py --reasoning-effort low \
  --workers 2 --timeout 900 --max-tokens 10240 --retry-errors \
  --output-dir ragsum/outputs/reproduction_gptoss_low
```

The default inputs are the four original CSVs in the repository root. Each contains 1,009 rows. `--limit` applies per input file. A separate output directory protects the archived results; interrupting a run and repeating the same command resumes from its checkpoints.

The four stored metric fields are `answer_relevancy`, `faithfulness`, `nv_context_relevance`, and `summary_score`. Only Faithfulness and Context Relevance are RAGSum-F1 components; Answer Relevancy is an additional evaluation field. The RAGAS summarization score is a distinct baseline.

The expected number of valid summaries for the original paper is 4,033, not 4,036. Inspect generation failures rather than repeatedly retrying them or treating missing scores as zero. Model weights, quantization, API behavior, and runtime dependencies can affect exact reproduction.

### Judge robustness checks

```bash
python ragsum/evaluate_nothink.py --judge qwen4 --limit 300 \
  --output-dir ragsum/outputs/reproduction_qwen4_nothink --retry-errors

python ragsum/evaluate_nothink.py --judge gemma4 --limit 300 \
  --output-dir ragsum/outputs/reproduction_gemma4_nothink --retry-errors
```

Use the same articles and valid pairs when comparing judges. The older GPT-4.1 outputs are already included in the input CSVs; the historical API settings were not fully documented.

### Compute the paper's RAGSum-F1

The saved `scores.csv` records the component scores and their statuses. The following offline example calculates the final paper metric from the original GPT-OSS checkpoints exported as CSV:

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("ragsum/outputs/gptoss_low")
for path in sorted(root.glob("sum_*_0_1000/scores.csv")):
    df = pd.read_csv(path)
    # In these archived original runs, the three invalid generation outputs
    # have unsuccessful Faithfulness status and are excluded by this mask.
    valid = df.loc[df["evaluation_status"].eq("ok")].copy()
    f = valid["faithfulness"].to_numpy(dtype=float)
    r = valid["nv_context_relevance"].to_numpy(dtype=float)
    valid["ragsum_f1"] = np.divide(
        2 * f * r, f + r, out=np.zeros_like(f), where=(f + r) != 0
    )
    print(path.parent.name, len(valid), valid["ragsum_f1"].mean())
```

For other datasets, independently screen outputs that are not genuine summaries before aggregating. The legacy `recap.py` and `compare_judges.py` aggregate component means before calculating their harmonic mean; those aggregate F1 columns are not identical to the mean of per-summary F1 values used in the manuscript. Do not substitute them for the paper's reported RAGSum-F1.

### Checkpoints and failure handling

Each evaluated input has its own folder:

| Artifact | Contents |
| --- | --- |
| `checkpoint.jsonl` | One appended record per evaluated metric, with status and error information; the last record for each row/metric is authoritative |
| `scores.csv` | Per-row inputs, scores, previous scores, statuses, errors and timings |
| `summary.json` | Component means and successful, failed and pending metric counts |
| `run.json` | Model and protocol configuration, input/code fingerprints and environment metadata |
| `report.json` | Summary of the inputs selected in that invocation, written at the run-directory level |

The code explicitly records metric failures rather than replacing them with numerical zeros. `--retry-errors` processes failed and missing metrics while preserving successful scores. Changing run settings or input contents can invalidate the stored fingerprint; use another output directory rather than modifying checkpoint metadata. The run-level `report.json` describes the inputs selected for that invocation, so consult the per-input summaries for the full archive.

## 6. Additional Qwen4/Gemma4 summarization experiments

The reproducibility branch also contains a separate extension using Qwen4-35B and Gemma4-31B as **summarizers**, not only as judges. The generation workflow supports both prompt styles on both datasets:

```bash
python ragsum/summarize.py --model qwen4 --limit 3
python ragsum/summarize.py --model gemma4 --limit 3
```

Remove `--limit` to generate all summaries. The resulting CSVs are evaluated with the independent GPT-OSS 120B judge or with the other model family (the wrappers guard against self-judging). Use a separate output directory for new experimental runs.

At the time of this README, the archived GPT-OSS evaluation of four larger-model configurations (Liputan6 abstractive and IndoSum extractive for both models) contains 4,036 complete rows and 16,144 successful metric records after retrying failures. These are **supplementary experiments**, not the 4,033-summary Qwen3/Gemma3 analysis reported above.

## 7. Responsible use, data and citation

- Report both RAGSum components, judge identity/settings, and the number of valid summaries together with RAGSum-F1.
- Compare candidate systems on the same articles and use confidence intervals rather than treating small mean differences as conclusive.
- Inspect low-scoring cases; use a complementary measure of coverage and human assessment where appropriate.
- Dataset text and reference summaries originate from the IndoSum and Liputan6 datasets. Cite their original publications and respect their redistribution terms. Availability in this repository does not grant additional rights to the original news articles.
- Local credentials, populated environment files, and private infrastructure details should not be published. Keep original experiment metadata and checkpoints secure; use sanitized copies for public sharing when needed.

If using this research, cite the accompanying manuscript:

> Salhazan Nasution, Ridi Ferdiana, and Rudy Hartanto. *Beyond ROUGE: RAGSum as Evaluation Metric for Abstractive and Extractive Summarization*. Manuscript.

The manuscript is referenced by title and authors; final publication details and DOI should be added once available.
