# Third-party notices

HinglishSense is intended for non-commercial educational demonstration. The following resources retain their respective licence terms. This document records attribution and does not grant additional rights.

| Resource | Published licence | Use |
|---|---|---|
| [COMI-LINGUA — Lingo Research Group, IIT Gandhinagar](https://huggingface.co/datasets/LingoIITGN/COMI-LINGUA) ([publication](https://aclanthology.org/2025.findings-emnlp.422/)) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Data cleaning, consensus annotations, training, evaluation and derived statistics |
| [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) ([paper](https://arxiv.org/abs/1911.02116)) | MIT | Fine-tuned encoder with shared task-specific heads |
| [google/mt5-small](https://huggingface.co/google/mt5-small) ([paper](https://arxiv.org/abs/2010.11934)) | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) | Fine-tuned task-conditioned translation and normalisation |
| [abhishekgautamm/lipi](https://huggingface.co/abhishekgautamm/lipi) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | Synthetic Roman-script augmentation and evaluation; not a runtime dependency |

## Changes

The project modifies dataset representations through cleaning, split isolation, consensus selection and synthetic transliteration. Pretrained transformer weights are fine-tuned for six tasks. These are project adaptations, not original upstream model releases, and no endorsement by the upstream authors is implied.

## Distribution review

Keep the trained weights private and do not release the synthetic dataset or grant a blanket permissive licence until the applicable rights and licence obligations have been reviewed. In particular, whether the LIPI licence applies to downstream generated data or derived weights needs separate assessment; private storage and educational use do not automatically settle that question.

Before distributing any upstream or modified model files (including tokenizer/configuration files already in the source repository), retain applicable upstream copyright and full licence texts, notices, and modification statements. Obtain the original texts from the pinned upstream repositories; this summary is not a replacement for them. Review third-party package and frontend asset licences as well. Do not treat the public inference demo as permission to redistribute model files.
