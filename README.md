# KD04403-Fake-News-Detection
KD04403 NLP GROUP PROJECT
# Fake News Detection on LIAR

KD04403 Natural Language Processing, Group 2. Faculty of Computing and Informatics, Universiti Malaysia Sabah.

This project classifies short US political claims from the LIAR dataset (Wang, 2017) as **FAKE** or **REAL**, and on PolitiFact's six-point scale. It compares five approaches on accuracy and cost:

| ID | Model | Approach |
|---|---|---|
| M0 | TF-IDF + logistic regression | Traditional machine learning baseline |
| M1 | DistilBERT | Full fine-tuning |
| M2 | Qwen2.5-7B-Instruct | Prompting (zero-shot, 3-shot, 6-shot), 4-bit |
| M3 | Llama-3.1-8B-Instruct | Prompting (zero-shot, 3-shot, 6-shot), 4-bit |
| M4 | Qwen2.5-7B-Instruct + QLoRA | Parameter-efficient fine-tuning (binary task) |

## Main results

Binary macro-F1 on the shared 500-claim test subset, using the configurations reported in the main results table.

| Model | Binary macro-F1 | 6-class macro-F1 | Latency per claim |
|---|---|---|---|
| Majority baseline | 0.361 | 0.057 | n/a |
| M0 TF-IDF + LR | 0.638 | 0.262 | ~1 ms (CPU) |
| M1 DistilBERT | 0.651 | 0.263 | ~5 ms (GPU) |
| M2 Qwen, zero-shot calibrated | 0.605 | 0.224 | 501 ms (GPU) |
| M3 Llama, zero-shot scoring | 0.634 | 0.257 | 567 ms (GPU) |
| M4 Qwen + QLoRA | 0.667 | n/a | 580 ms (GPU) |

Each score has a 95% bootstrap confidence interval of about ±0.04. Among the pairs tested, QLoRA over calibrated prompting (M4 vs M2, +0.062) is the only clear difference. M4, M1, M0 and M3 cannot be separated on this test set, so the smaller models give the best balance of performance and cost.

## Repository structure

```
├── app/
│   └── gradio_app.py        # Demo: M1 and M4 side by side
├── notebooks/
│   ├── 01_data_eda.ipynb             # Load LIAR, checks, EDA, 500-claim test subset
│   ├── 02_baseline_tfidf.ipynb       # M0
│   ├── 03_finetune_distilbert.ipynb  # M1 (+ E6 metadata model)
│   ├── 04_llm_prompting.ipynb        # M2, M3: prompting, label scoring, calibration
│   ├── 05_qlora_qwen.ipynb           # M4
│   ├── 06_demo.ipynb                 # Gradio demo
│   └── 07_results_comparison.ipynb   # Final tables, bootstrap CIs, figures
├── results/
│   └── test_subset_500_ids.csv       # IDs of the shared test subset
└── src/
    ├── data.py              # Download, load and clean LIAR; remove train/test overlap
    ├── labels.py            # Label maps (6-class and binary)
    ├── preprocess.py        # Text cleaning
    ├── prompt_templates.py  # Prompts for M2, M3, M4
    ├── prompts.py           # Prompt builder and label parser
    ├── output_parser.py     # Reads a label from model output
    └── evaluate.py          # Shared metrics, timing, memory and saving
```

## How to run

All notebooks run on **Google Colab with a T4 GPU** (notebooks 01 and 02 also run on CPU).

1. Add the shared project folder to your Google Drive as `MyDrive/KD04403-FAKE-NEWS-DETECTION`. Models, predictions and metrics are saved there.
2. For Llama, request access to `meta-llama/Llama-3.1-8B-Instruct` on Hugging Face, then add your token as a Colab secret named `HF_TOKEN`. Never paste tokens into code.
3. Run the notebooks in order: **01 → 02 → 03 → 04 → 05 → 07**. Run 06 for the demo once M1 and M4 are trained.

Each notebook clones this repository and imports the shared code from `src/`. LIAR is downloaded from its original source in notebook 01.

## Data

- **LIAR** (Wang, 2017): 12,836 PolitiFact-rated statements with fixed train, validation and test splits.
- Binary mapping: pants-fire, false, barely-true → FAKE; half-true, mostly-true, true → REAL.
- Ten training rows whose statements also appear in validation or test are removed (train = 10,259).
- The LLMs and M4 are evaluated on a 500-claim test subset stratified by the six-class label (seed 42). M0 and M1 are also evaluated on the full test set (1,283 claims).

## Reproducibility

- Seed 42 for subset sampling, few-shot example selection and training.
- Greedy decoding for all LLM outputs.
- Every run saves its predictions (CSV) and metrics (JSON) with the configuration, library versions, GPU and date.

## Demo

`06_demo.ipynb` launches a Gradio app with a temporary public link. Enter a claim or pick an example. The app shows M1's and M4's predictions and response times, plus the PolitiFact rating when the claim is in the test set. The tool is meant to support human fact-checkers; it does not decide what is true.

## Team

| Member | Name | Responsibilities |
|---|---|---|
| A (leader) | Thassveny A/P Suria Kumaran | Data, M0, shared evaluation code, results comparison |
| B | Allen Paul Justinus Situ | M1 (DistilBERT), demo |
| C | Goo Xin Yi | M2 and M3 (prompting) |
| D | Maniemalar A/P Moneyual | M4 (QLoRA) |

## Licences and acknowledgements

- LIAR dataset: Wang, W. Y. (2017). *"Liar, liar pants on fire": A new benchmark dataset for fake news detection.* ACL 2017. Used for academic purposes only.
- Qwen2.5-7B-Instruct: Apache License 2.0.
- Llama 3.1: Meta Llama 3.1 Community License.
- DistilBERT: Sanh et al. (2019).
- QLoRA: Dettmers et al. (2023).

AI tools used in this project are declared in Section 7.2 of the report.
