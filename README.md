# HinglishSense

### A Robust Multitask NLP Framework for Linguistic Analysis of Hindi-English Code-Mixed Text

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E)
![Status](https://img.shields.io/badge/Status-In%20Development-blue)

## Overview

**HinglishSense** is a multilingual natural language processing framework designed to analyse Hindi-English code-mixed text across Roman, Devanagari and mixed-script inputs.

Code-mixed communication presents challenges including inconsistent transliteration, informal spelling, grammatical ambiguity, frequent language switching and limited annotated resources. HinglishSense investigates these challenges through a comparative study of traditional machine learning, structured sequence modelling, recurrent neural networks and pretrained multilingual Transformers.

The project aims to integrate six NLP capabilities into a unified inference pipeline and an interactive web application.

## NLP Tasks

| Task | Description | Output |
|---|---|---|
| Language Identification (LID) | Identify the language of each token | Hindi, English or Other |
| Matrix Language Identification (MLI) | Identify the dominant grammatical language of a sentence | Hindi or English |
| Part-of-Speech Tagging (POS) | Identify grammatical categories | 14 POS classes |
| Named Entity Recognition (NER) | Identify and categorise named entities | 10 flat token-level classes |
| Machine Translation (MT) | Translate code-mixed text into English | English sentence |
| Text Normalisation (TN) | Normalise informal and non-standard text | Normalised sentence |

### Illustrative example

**Input:** `Kal office mein meeting hai.`

| Token | Language | POS |
|---|---|---|
| Kal | Hindi | ADV |
| office | English | NOUN |
| mein | Hindi | ADP |
| meeting | English | NOUN |
| hai | Hindi | VERB |
| . | Other | X |

- **Matrix language:** Hindi
- **English translation:** There is a meeting at the office tomorrow.

This example illustrates intended system behaviour; it is not an end-to-end benchmark result.

## System Architecture

```mermaid
flowchart TD
    A[Hindi-English Code-Mixed Text] --> B[Tokenisation and Input Processing]
    B --> C[Shared XLM-R Encoder - planned]
    C --> D[LID Head]
    C --> E[MLI Head]
    C --> F[POS Head]
    C --> G[NER Head]
    B --> H[Multilingual Generation Model - planned]
    H --> I[English Translation]
    H --> J[Text Normalisation]
    D --> K[Integrated Linguistic Output]
    E --> K
    F --> K
    G --> K
    I --> K
    J --> K
    K --> L[Interactive Web Application - planned]
```

The proposed shared encoder architecture is evaluated against independent task-specific models to investigate positive and negative transfer, model efficiency and robustness.

## Dataset

The project uses [COMI-LINGUA](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA), a Hindi-English code-mixed dataset released by LingoIITGN at IIT Gandhinagar.

- **Dataset revision:** `0214cb358e59e36da60e01d3d59ddd24df897749`
- **Original release:** 181,463 task-specific records
- **Processed dataset:** 142,393 task-specific records
- **Annotation strategy:** Human annotation consensus for classification; representative human references for generation, with alternative references retained

Record counts are task instances, not necessarily unique sentences.

### Final processed dataset distribution

| Task | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| LID | 16,425 | 1,805 | 4,951 | 23,181 |
| MLI | 16,543 | 1,836 | 5,000 | 23,379 |
| POS | 16,037 | 1,784 | 4,999 | 22,820 |
| NER | 13,739 | 1,522 | 5,000 | 20,261 |
| MT | 16,431 | 1,774 | 5,000 | 23,205 |
| TN | 22,126 | 2,421 | 5,000 | 29,547 |
| **Total** | **101,301** | **11,142** | **29,950** | **142,393** |

## Data Engineering and Preprocessing

The preprocessing pipeline addresses annotation inconsistency, dataset leakage and reproducibility:

- Dataset profiling, missing-value analysis and duplicate detection.
- Human annotation validation and majority-vote consensus.
- Fleiss' kappa analysis of inter-annotator agreement.
- Harmonisation of inconsistent LID label conventions.
- Global cross-task train/test overlap detection and removal.
- Group-aware training/validation separation across all six tasks.
- Unicode-aware token alignment and formatting-aware POS annotation recovery.
- Preservation of unresolved token labels using masked supervision.
- Script distribution, Code-Mixing Index (CMI) and language-switching analysis.
- Multi-reference handling for translation and normalisation.
- First-subword supervision for Transformer token classification.
- Unknown-token fallback for annotated tokens removed by tokenizer normalisation.

The original dataset exhibited substantial cross-partition overlap, including 82.4% exact sentence overlap in the official LID train/test split. The cleaned benchmark removes detected overlap under the implemented normalised sentence-grouping policy. This does not guarantee absence of semantic duplicates or pretraining contamination.

## Models

| Architecture | LID | MLI | POS | NER | MT | TN | Status |
|---|:---:|:---:|:---:|:---:|:---:|:---:|---|
| Majority baseline | ✓ | ✓ | ✓ | ✓ | — | — | Complete |
| Logistic Regression | ✓ | ✓ | — | — | — | — | Complete |
| Conditional Random Fields | ✓ | — | ✓ | ✓ | — | — | Complete |
| CharCNN-BiLSTM | ✓ | ✓ | ✓ | ✓ | — | — | Complete |
| Independent XLM-R | ✓ | ✓ | ✓ | ✓ | — | — | Preprocessing complete; training pending |
| Shared multitask XLM-R | ✓ | ✓ | ✓ | ✓ | — | — | Planned |
| Multilingual sequence-to-sequence model (mT5 candidate) | — | — | — | — | ✓ | ✓ | Planned |

Checkmarks indicate experimental scope, not completion status.

### Traditional Machine Learning

Logistic Regression combines character/word TF-IDF features with lexical, script and contextual features. Standard and class-weighted variants are compared, with L-BFGS optimisation used to resolve the initial LID convergence warnings.

Linear-chain CRFs learn input-dependent scores and neighbouring label transitions. Partially annotated training sequences are divided into contiguous resolved segments to avoid artificial transitions across unresolved labels.

### Character-Aware BiLSTM

The neural baseline combines:

- 128-dimensional trainable word embeddings.
- 32-dimensional character embeddings and a 64-channel character CNN.
- Bidirectional LSTM with 128 hidden units per direction.
- Task-specific token or sentence classification heads.
- Dynamic padding, packed sequences and masked cross-entropy.
- AdamW optimisation, gradient clipping and early stopping.

### Transformer Framework

The planned Transformer experiments use `FacebookAI/xlm-roberta-base` for independent classification and shared multitask learning. Tokenisation and annotation alignment for all four linguistic tasks are complete and verified.

## Experimental Results

### Validation Macro-F1

| Model | LID | MLI | POS | NER |
|---|---:|---:|---:|---:|
| Majority baseline | 27.41% | 48.83% | 2.32% | 9.22% |
| Logistic Regression | 95.14% | 89.98% | — | — |
| CRF | 95.21% | — | 85.81% | **85.21%** |
| CharCNN-BiLSTM | **95.32%** | **93.14%** | **85.91%** | 69.45% |

### Best completed models by validation Macro-F1

| Task | Model | Accuracy | Macro-F1 |
|---|---|---:|---:|
| LID | CharCNN-BiLSTM | 96.74% | 95.32% |
| MLI | Balanced CharCNN-BiLSTM | 98.80% | 93.14% |
| POS | CharCNN-BiLSTM | 90.14% | 85.91% |
| NER | CRF | 92.86% | 85.21% |

These are **validation results**, not official held-out test results. Macro-F1 is computed over classes with ground-truth support. NER is evaluated using flat token labels rather than gold BIO entity spans.

### Key Findings

- Class weighting improves minority-language recognition, with balanced BiLSTM achieving the strongest completed MLI Macro-F1.
- Character-aware representations provide spelling information for out-of-vocabulary words: validation word OOV rates range from approximately 10.9% to 17.5%, while character OOV rates remain below 0.004%.
- BiLSTM correctly resolves selected Hindi-English lexical ambiguities that challenge traditional models.
- NER BiLSTM achieves 85.30% entity-token F1 compared with 84.59% for CRF, despite substantially lower Macro-F1 due largely to rare entity categories.
- Qualitative experiments expose significant Roman-script NER weaknesses, motivating script-aware augmentation and dedicated robustness evaluation.
- The small differences between LID and POS models should not be interpreted as statistically significant without further analysis.

## Evaluation Strategy

- Accuracy, macro precision, macro recall, Macro-F1, weighted F1 and balanced accuracy.
- Class-wise classification reports and confusion matrices.
- Entity-token precision, recall and F1 for NER.
- Training curves, model size and computational efficiency.
- Planned generation evaluation using BLEU, chrF and task-appropriate normalisation metrics.
- Planned script-wise, code-mixing, lexical ambiguity and robustness evaluation.
- Validation-only model selection, followed by held-out official test evaluation.

## Repository Structure

The following is the intended repository layout; planned files will be added as implementation progresses.

```text
HinglishSense/
├── 01_Data_Analysis_and_Preprocessing.ipynb
├── 02_Linguistic_Analysis.ipynb
├── 03_Translation_and_Normalisation.ipynb  # planned
├── 04_Integration_and_Evaluation.ipynb    # planned
├── artifacts/                            # generated datasets and metadata
├── models/                               # trained checkpoints
├── results/                              # metrics and experimental reports
├── app.py                                # planned web application
├── requirements.txt                      # planned dependency manifest
└── README.md
```

Large datasets and checkpoints are maintained separately from source control. Generated artifacts may not be included in the GitHub repository.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, Jupyter Notebooks |
| Machine learning | scikit-learn, sklearn-crfsuite, SciPy |
| Deep learning | PyTorch |
| Transformers | Hugging Face Transformers, Tokenizers, Accelerate |
| Data processing | Hugging Face Datasets, NumPy, Pandas |
| Visualisation | Matplotlib, Seaborn |
| Development and training | VS Code, Google Colab, Kaggle (alternative GPU environment) |
| Artifact storage | Google Drive |
| Planned deployment | Gradio and cloud-hosted inference |

## Getting Started

Clone this repository using its GitHub clone URL and open the notebooks in VS Code or Jupyter.

Core dependencies used in the completed stages include:

```bash
pip install datasets numpy pandas scipy scikit-learn sklearn-crfsuite matplotlib seaborn joblib tqdm
```

Install PyTorch appropriate for your CPU/CUDA environment using the [official installation guide](https://pytorch.org/get-started/locally/). For Transformer experiments, use the compatible Transformers, Hugging Face Hub, Tokenizers and Accelerate versions verified in the notebook. Restart the kernel after changing installed packages.

Run Notebook 01 to generate processed artifacts, followed by Notebook 02 to reproduce the linguistic experiments. Alternatively, restore previously saved artifacts and use the notebook's runtime recovery cells to avoid retraining completed models.

Update project paths for your environment. Google Drive mounting is Colab-specific; Kaggle requires separately attached or transferred artifacts. GPU acceleration is recommended for Transformer fine-tuning.

## Project Status and Roadmap

- [x] Dataset analysis and annotation auditing
- [x] Cross-task overlap removal and group-aware splitting
- [x] Majority-class baselines
- [x] Logistic Regression and optimisation refinement
- [x] Conditional Random Fields
- [x] Character-aware BiLSTM
- [x] XLM-R tokenisation, alignment and persistent artifact storage
- [ ] Independent XLM-R fine-tuning
- [ ] Shared multitask Transformer training
- [ ] Script-aware augmentation and robustness evaluation
- [ ] Machine translation and text normalisation
- [ ] Final held-out evaluation and integrated inference pipeline
- [ ] Interactive web application and cloud deployment

## References

- [COMI-LINGUA dataset](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA)
- [COMI-LINGUA research paper — Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.422/)
- [XLM-RoBERTa Base model](https://huggingface.co/FacebookAI/xlm-roberta-base)
- [XLM-R research paper](https://aclanthology.org/2020.acl-main.747/)
- [mT5 research paper](https://aclanthology.org/2021.naacl-main.41/)

## Academic Context

Developed as an undergraduate Natural Language Processing course project in the B.Tech Artificial Intelligence and Data Science programme at IIIT Raichur.

## Acknowledgements

The project acknowledges the creators and annotators of COMI-LINGUA, the maintainers of the open-source libraries used in the experiments, and the researchers behind the underlying model architectures.

Dataset and pretrained-model usage remains subject to their respective licences. A separate repository licence should be selected before distributing the project under an open-source licence.
