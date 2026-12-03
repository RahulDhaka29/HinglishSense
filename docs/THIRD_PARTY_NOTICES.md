# Third-Party Resources and Attribution

HinglishSense is a non-commercial NLP application for Hindi-English code-mixed text analysis.

## Dataset

**COMI-LINGUA**

- Source: https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA
- Publication: https://aclanthology.org/2025.findings-emnlp.422/
- Licence: CC BY 4.0
- Usage: Dataset preprocessing, model training and evaluation across six NLP tasks.

## Pretrained Models

### XLM-RoBERTa Base

- Source: https://huggingface.co/FacebookAI/xlm-roberta-base
- Licence: MIT
- Usage: Shared multitask linguistic analysis model.

### mT5-small

- Source: https://huggingface.co/google/mt5-small
- Licence: Apache 2.0
- Usage: Shared machine translation and text normalisation model.

### LIPI

- Source: https://huggingface.co/abhishekgautamm/lipi
- Licence: CC BY-NC-SA 4.0
- Usage: Synthetic Roman-script data augmentation and robustness evaluation.
- LIPI is not required for application runtime inference.

## Modifications

HinglishSense implements dataset cleaning, annotation consensus processing, cross-task split isolation, task-specific classification heads, multitask fine-tuning, script augmentation and comparative evaluation.

## Distribution

Original third-party resources remain subject to their respective licences. This document does not grant additional redistribution rights.

Trained model weights are currently maintained in a private repository pending final distribution review.

The application is intended for non-commercial demonstration and educational use.