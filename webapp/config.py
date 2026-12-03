
"""
HinglishSense — Central Application Configuration.

Loads the original deployment metadata and defines
application-wide paths and inference settings.
"""

import json
import os
from pathlib import Path


# ==================================================
# PROJECT DIRECTORIES
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

WEBAPP_ROOT = PROJECT_ROOT / "webapp"

ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

MODEL_ROOT = ARTIFACT_ROOT / "models"

METADATA_ROOT = ARTIFACT_ROOT / "metadata"

EVALUATION_ROOT = ARTIFACT_ROOT / "evaluation"

FIGURE_ROOT = ARTIFACT_ROOT / "figures"


# ==================================================
# METADATA LOADING
# ==================================================

def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


DEPLOYMENT_MANIFEST = load_json(
    ARTIFACT_ROOT / "deployment_manifest.json"
)

LABEL_MAPPINGS = load_json(
    METADATA_ROOT / "label_mappings.json"
)

EVALUATION_SUMMARY = load_json(
    METADATA_ROOT / "evaluation_summary.json"
)


# ==================================================
# LINGUISTIC MODEL CONFIGURATION
# ==================================================

LINGUISTIC_CONFIG = DEPLOYMENT_MANIFEST["linguistic"]

LINGUISTIC_WEIGHTS = (
    ARTIFACT_ROOT / LINGUISTIC_CONFIG["weights"]
)

LINGUISTIC_ARCHITECTURE = (
    ARTIFACT_ROOT / LINGUISTIC_CONFIG["architecture_source"]
)

LINGUISTIC_ENCODER_CONFIG = (
    ARTIFACT_ROOT / LINGUISTIC_CONFIG["encoder_config"]
)

LINGUISTIC_TOKENIZER = (
    ARTIFACT_ROOT / LINGUISTIC_CONFIG["tokenizer"]
)

LINGUISTIC_MAX_LENGTH = (
    LINGUISTIC_CONFIG["inference"]["max_sequence_length"]
)


# ==================================================
# GENERATIVE MODEL CONFIGURATION
# ==================================================

GENERATIVE_CONFIG = DEPLOYMENT_MANIFEST["generative"]

GENERATIVE_MODEL_DIR = (
    ARTIFACT_ROOT / GENERATIVE_CONFIG["model_directory"]
)

GENERATIVE_MAX_SOURCE_LENGTH = (
    GENERATIVE_CONFIG["max_source_length"]
)

GENERATIVE_MAX_NEW_TOKENS = (
    GENERATIVE_CONFIG["max_new_tokens"]
)

TASK_PREFIXES = GENERATIVE_CONFIG["task_prefixes"]

DECODING_CONFIG = GENERATIVE_CONFIG["decoding"]


# ==================================================
# NLP TASK DEFINITIONS
# ==================================================

LINGUISTIC_TASKS = ("LID", "MLI", "POS", "NER")

GENERATIVE_TASKS = ("MT", "TN")

SUPPORTED_TASKS = LINGUISTIC_TASKS + GENERATIVE_TASKS

TASK_NAMES = {
    "LID": "Language Identification",
    "MLI": "Matrix Language Identification",
    "POS": "Part-of-Speech Tagging",
    "NER": "Named Entity Recognition",
    "MT": "Machine Translation",
    "TN": "Text Normalisation",
}

LANGUAGE_NAMES = {
    "hi": "Hindi",
    "en": "English",
    "ot": "Other",
}

NER_NON_ENTITY_LABEL = "X"


# ==================================================
# APPLICATION SETTINGS
# ==================================================

APP_NAME = "HinglishSense"

APP_VERSION = "1.0.0"

DEVICE = "cpu"

PRECISION = "float32"

MODEL_LOADING_MODE = os.getenv(
    "HINGLISHSENSE_MODEL_MODE",
    "sequential"
)

# Conservative CPU thread count for initial testing.
CPU_THREADS = int(
    os.getenv("HINGLISHSENSE_CPU_THREADS", "4")
)

# Application input safety limit.
MAX_INPUT_CHARACTERS = 2000

# Actual model token limits will also be checked
# during inference.

HOST = "127.0.0.1"

PORT = 5000

DEBUG = False


# ==================================================
# CONFIGURATION VALIDATION
# ==================================================

def validate_configuration():

    required_paths = {
        "Linguistic weights": LINGUISTIC_WEIGHTS,
        "Linguistic architecture": LINGUISTIC_ARCHITECTURE,
        "Encoder configuration": LINGUISTIC_ENCODER_CONFIG,
        "Linguistic tokenizer": LINGUISTIC_TOKENIZER,
        "Generative configuration":
            GENERATIVE_MODEL_DIR / "config.json",
        "Generative weights":
            GENERATIVE_MODEL_DIR / "model.safetensors",
        "Generative tokenizer":
            GENERATIVE_MODEL_DIR / "tokenizer.json",
        "Label mappings":
            METADATA_ROOT / "label_mappings.json",
        "Evaluation summary":
            METADATA_ROOT / "evaluation_summary.json",
    }

    for name, path in required_paths.items():

        if not path.exists():
            raise FileNotFoundError(
                f"{name} not found: {path}"
            )

        print(f"[PASS] {name}")

    assert set(LABEL_MAPPINGS) >= set(LINGUISTIC_TASKS)

    assert set(TASK_PREFIXES) == set(GENERATIVE_TASKS)

    assert set(DECODING_CONFIG) == set(GENERATIVE_TASKS)

    assert MODEL_LOADING_MODE in {
        "sequential",
        "persistent"
    }

    assert CPU_THREADS > 0

    print("\nApplication configuration: PASS")


if __name__ == "__main__":

    print("=" * 70)
    print(f"{APP_NAME} — Application Configuration")
    print("=" * 70)

    print("Project root:", PROJECT_ROOT)
    print("Device:", DEVICE)
    print("Precision:", PRECISION)
    print("Model loading:", MODEL_LOADING_MODE)
    print("CPU threads:", CPU_THREADS)
    print("Supported tasks:", ", ".join(SUPPORTED_TASKS))

    print()

    validate_configuration()
