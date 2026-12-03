<div align="center">
  <img src="webapp/static/images/favicon.svg" alt="HinglishSense logo" width="76" />
  <h1>HinglishSense</h1>
  <p><strong>Two languages. One understanding.</strong></p>
  <p>A multitask NLP framework for Hindi–English code-mixed text.</p>
  <p><a href="https://hinglish-sense.vercel.app/">Live Demo</a> · <a href="https://hinglish-sense.vercel.app/analyzer">Text Analyzer</a> · <a href="https://hinglish-sense.vercel.app/insights">Model Insights</a></p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" />
  <img alt="Flask" src="https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white" />
  <img alt="Vercel" src="https://img.shields.io/badge/Deployed_on-Vercel-000000?logo=vercel" />
</div>

## Overview

HinglishSense brings six NLP tasks into one interactive application for Hindi–English code-mixed text. It supports linguistic analysis, English translation and text normalisation using two fine-tuned multilingual transformer models rather than six separate neural models.

The application includes selectable tasks, interactive word annotations, language distributions, named-entity summaries, model confidence scores, JSON/CSV exports, light and dark themes, and a dashboard of official test results. Inference runs on the project's own model weights without an external AI inference API.

| 6 NLP tasks | 66.20% fewer parameters | 87.13% joint linguistic Macro F1 | 29,950 test records |
|:---:|:---:|:---:|:---:|

## Application Preview

### Homepage

![HinglishSense homepage](docs/screenshots/home.jpeg)

### Interactive Analyzer

![Text analyzer](docs/screenshots/analyzer.jpeg)

### Linguistic Analysis

![Analysis results](docs/screenshots/results.jpeg)

### Model Insights

![Model performance dashboard](docs/screenshots/insights.jpeg)

## Capabilities

| Task | Description |
|---|---|
| Language Identification (LID) | Classify individual words as Hindi, English or Other. |
| Matrix Language Identification (MLI) | Predict the dominant grammatical language of a sentence. |
| Part-of-Speech Tagging (POS) | Assign grammatical categories using 14 labels. |
| Named Entity Recognition (NER) | Identify entity types using flat token labels. |
| Machine Translation (MT) | Generate an English translation of code-mixed input. Experimental. |
| Text Normalisation (TN) | Generate a normalised version of noisy text, primarily Roman-script Hinglish. Experimental. |

## Architecture

```mermaid
flowchart TD
    A[Hindi-English text] --> B[Flask API and input validation]
    B --> C[Task selection and model manager]
    C --> D[Script-augmented shared XLM-R]
    C --> E[Shared mT5]
    D --> F[LID]
    D --> G[MLI]
    D --> H[POS]
    D --> I[NER]
    E --> J[English translation]
    E --> K[Text normalisation]
    F & G & H & I & J & K --> L[Interactive results and exports]
```

**Linguistic component:** XLM-RoBERTa-base with three token-classification heads and one sentence-classification head. First-subword alignment connects predictions to source words. Script augmentation targets Roman-script NER robustness.

**Generative component:** mT5-small with task-conditioned prefixes for translation and normalisation. Continued training and task-specific decoding controls reduce repetition and generation-limit failures.

**Serving:** Lazy imports, lazy model loading, sequential model switching, per-process inference locking and CPU inference reduce deployment resource requirements. The original FP32 weights are restored from a private Hugging Face repository at a pinned revision and verified by SHA-256 during the Vercel build.

## Dataset and methodology

The project uses [COMI-LINGUA](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA), a Hindi–English code-mixed dataset with six annotated tasks. See the [dataset publication](https://aclanthology.org/2025.findings-emnlp.422/).

| Task | Training | Validation | Official test |
|---|---:|---:|---:|
| LID | 16,425 | 1,805 | 4,951 |
| MLI | 16,543 | 1,836 | 5,000 |
| POS | 16,037 | 1,784 | 4,999 |
| NER | 13,739 | 1,522 | 5,000 |
| MT | 16,431 | 1,774 | 5,000 |
| TN | 22,126 | 2,421 | 5,000 |
| **Total** | **101,301** | **11,142** | **29,950** |

Counts are task records after preprocessing, not unique sentences across tasks. Training counts exclude synthetic augmentation.

1. **Data preparation:** Clean and align annotations, resolve labels through annotator consensus, preserve valid generation references and isolate normalized sentence groups across task splits.
2. **Linguistic modelling:** Compare majority, logistic regression, CRF, character-aware BiLSTM and independent XLM-R baselines against a shared multitask encoder.
3. **Script robustness:** Create synthetic Roman-script NER examples and compare augmentation against a matched continued-training control.
4. **Generative modelling:** Train independent and shared mT5 models; investigate repetition and annotation mismatches; apply continued training and optimized decoding.
5. **Final evaluation:** Evaluate on held-out official test records, verify predictions and references, compare models and compute paired source-group bootstrap confidence intervals.
6. **Deployment:** Export validated models, integrate Flask and the browser interface, test inference and deploy on Vercel.

## Official test results

### Linguistic tasks

All scores below are Macro F1 percentages except the final accuracy column.

| Task | Independent XLM-R | Shared XLM-R | Continued-training control | Final augmented XLM-R | Final accuracy |
|---|---:|---:|---:|---:|---:|
| LID | 97.00 | 97.13 | 97.25 | 97.29 | 98.01 |
| MLI | 74.78 | 76.31 | 78.34 | 78.07 | 99.08 |
| POS | 89.04 | 89.52 | 89.55 | 89.21 | 92.47 |
| NER | 72.14 | 83.77 | 84.02 | 83.95 | 96.72 |
| **Joint mean** | **83.24** | **86.68** | **87.29** | **87.13** | — |

Final NER entity-token F1 is **93.46%**, compared with 93.04% for independent XLM-R. The augmented model was selected using validation robustness evidence, not because it maximizes every official test metric.

![Linguistic test results](artifacts/figures/final_linguistic_performance.png)

### Generative tasks

| Task | Model | Multi-reference BLEU ↑ | Multi-reference chrF++ ↑ | WER ↓ | CER ↓ |
|---|---|---:|---:|---:|---:|
| MT | Identity copy | 8.13 | 18.37 | 111.72% | 87.52% |
| MT | Recovered independent mT5 | 18.30 | 39.15 | 79.07% | 60.11% |
| MT | Final shared mT5 | **20.09** | **40.91** | **76.52%** | **57.70%** |
| TN | Identity copy | 57.32 | 75.79 | 38.31% | 14.14% |
| TN | Recovered independent mT5 | 71.45 | 82.41 | 27.35% | 9.65% |
| TN | Final shared mT5 | **72.02** | **82.71** | **26.96%** | **9.51%** |

The shared model improved 13 of 14 reported comparison metrics and tied the remaining metric. All 20,000 neural generative test outputs terminated without reaching the generation limit. These overlap-based metrics do not establish semantic translation accuracy.

![Generative test results](artifacts/figures/final_generative_performance.png)

### Parameter efficiency

| Component | Independent parameters | Shared parameters | Reduction |
|---|---:|---:|---:|
| Linguistic | 1,110,425,117 | 278,065,949 | 74.96% |
| Generative | 600,353,536 | 300,176,768 | 50.00% |
| **Complete framework** | **1,710,778,653** | **578,242,717** | **66.20%** |

![Parameter efficiency](artifacts/figures/final_parameter_efficiency.png)

### Script robustness and statistical evaluation

On a paired 500-sentence synthetic Roman-script NER validation challenge, entity-token F1 rose from 67.28% (baseline) to 68.68% (matched control) and 81.38% (augmentation). The improvement over the control was 12.70 percentage points (95% bootstrap CI: 10.29–15.20).

On a separate 500-sentence synthetic MT validation challenge, multi-reference chrF++ fell from 41.06 on original input to 32.02 after romanisation. This identifies an unresolved script robustness limitation.

Official test comparisons use 5,000 paired source-group bootstrap resamples. The shared generative model's eight tested metric improvements have individual 95% intervals excluding zero. These intervals describe uncertainty over evaluated examples, not variability across repeated training runs; no multiple-comparison adjustment is claimed.

![Script robustness](artifacts/figures/final_script_robustness_summary.png)

Full tables and plots are available in [artifacts/evaluation](artifacts/evaluation/) and [artifacts/figures](artifacts/figures/).

## Technology stack

| Layer | Technologies |
|---|---|
| Modelling | Python, PyTorch, Hugging Face Transformers, scikit-learn, CRF, BiLSTM |
| Training | Google Colab, Kaggle, distributed data parallel training |
| Evaluation | NumPy, pandas, SacreBLEU, RapidFuzz, paired bootstrap |
| Backend | Flask, JSON REST endpoints, safetensors |
| Frontend | HTML, CSS, JavaScript, Chart.js |
| Deployment | GitHub, private Hugging Face Hub model storage, Vercel |

## Repository structure

```text
HinglishSense/
├── notebooks/
│   ├── 01_Data_Analysis_and_Preprocessing.ipynb
│   ├── 02_Linguistic_Analysis.ipynb
│   ├── 03A_Translation_and_Normalisation.ipynb
│   ├── 03B_Generative_Modelling_Kaggle.ipynb
│   └── 04_Final_Evaluation_and_Comparative_Analysis.ipynb
├── artifacts/          # Evaluation, figures, metadata and model configs
├── deployment/         # Weight upload, restoration and build scripts
├── scripts/            # Training and artifact verification utilities
├── tests/              # API and inference tests
├── webapp/             # Flask app, inference, templates and static assets
├── docs/               # Third-party notices
├── app.py              # Vercel entry point
├── requirements.txt
└── vercel.json
```

## Local setup

The live demo is the easiest way to use the application. Full local inference requires authorised access to the private trained weights; cloning this repository alone does not provide them.

Use Python 3.12 and run the following from the project root (Windows PowerShell):

```powershell
git clone https://github.com/RahulDhaka29/HinglishSense.git
cd HinglishSense
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Authorised maintainers can supply `HF_TOKEN` securely through their environment, then run:

```powershell
python -m deployment.download_models
python -m webapp.config
python -m webapp.app
```

Alternatively, restore the original deployment archive into `artifacts/` and use `python -m deployment.download_models --verify-only` before launching the app. Open `http://127.0.0.1:5000/`.

The two weights total approximately 2.15 GiB; additional RAM and storage are required for dependencies and inference. Sequential loading is the default. Keep credentials out of source code and notebooks.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Service status (does not load models) |
| GET | `/api/models` | Model information and limitations |
| POST | `/api/analyze` | Run selected NLP tasks |
| GET | `/api/evaluation` | Evaluation summary |
| GET | `/api/evaluation/files` | Available metric files |
| GET | `/api/figures` | Available evaluation figures |

Example request:

```json
{
  "text": "आज मैं college जा रहा हूँ।",
  "tasks": ["LID", "MLI", "POS", "NER"]
}
```

Send this JSON to `/api/analyze` with `Content-Type: application/json`. Inputs are limited to 2,000 characters and additional model token limits apply. Concurrent requests to a busy process may receive HTTP 429. The hosted demo may have cold starts and free-tier usage constraints.

## Testing

```powershell
python -W error::ResourceWarning -m tests.test_api
python -m tests.test_inference_stability
```

Local results: **17/17 API tests and 10/10 inference stability tests passed**. Live Vercel inference has been exercised by the project maintainer. This is not a guarantee of correctness for every input or of production-scale load capacity.

## Limitations

- Translation can omit content, invent details or copy Roman-script input instead of translating it.
- Normalisation may change meaning or language; it is not a general-purpose English grammar correction system.
- Matrix-language test data is heavily imbalanced (98.9% Hindi), so accuracy alone is misleading.
- Rare NER classes have limited support; entity spans are heuristically grouped from flat token predictions. Confidence scores are not calibrated.
- Synthetic Roman-script evaluation does not demonstrate robustness to all naturally occurring conversational Hinglish.
- Some generative annotations disagree or contain mismatched references. No claim of state-of-the-art or commercial reliability is made.

## Attribution and usage

Developed as a team NLP project and deployed as an educational demonstration. See [third-party notices](docs/THIRD_PARTY_NOTICES.md) for dataset and pretrained model attribution. Trained weights are private pending distribution review. No blanket open-source licence is granted by this README.
