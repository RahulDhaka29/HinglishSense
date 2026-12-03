
"""Memory-efficient model loading for HinglishSense."""

import gc
import importlib.util
import time
import logging
import threading
from dataclasses import dataclass
from typing import Any

import torch

from accelerate import init_empty_weights
from safetensors.torch import load_file
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from webapp.config import (
    DEVICE,
    CPU_THREADS,
    MODEL_LOADING_MODE,
    LINGUISTIC_CONFIG,
    LINGUISTIC_WEIGHTS,
    LINGUISTIC_ARCHITECTURE,
    LINGUISTIC_ENCODER_CONFIG,
    LINGUISTIC_TOKENIZER,
    GENERATIVE_CONFIG,
    GENERATIVE_MODEL_DIR,
)


logger = logging.getLogger(__name__)

torch.set_num_threads(CPU_THREADS)


@dataclass
class ModelBundle:
    model: Any
    tokenizer: Any
    parameters: int
    loading_seconds: float


def load_original_architecture():
    """Import the original exported XLM-R architecture."""

    spec = importlib.util.spec_from_file_location(
        "hinglishsense_xlmr_architecture",
        LINGUISTIC_ARCHITECTURE,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Unable to import the linguistic architecture."
        )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.SharedMultitaskXLMR


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def validate_loaded_model(model, expected_parameters):

    actual_parameters = count_parameters(model)

    if actual_parameters != expected_parameters:
        raise RuntimeError(
            f"Parameter mismatch: expected "
            f"{expected_parameters:,}, "
            f"received {actual_parameters:,}"
        )

    if any(p.is_meta for p in model.parameters()):
        raise RuntimeError(
            "Some model parameters remain uninitialised."
        )

    if any(b.is_meta for b in model.buffers()):
        raise RuntimeError(
            "Some model buffers remain uninitialised."
        )

    return actual_parameters


def load_linguistic_model():
    """Restore the original four-task shared XLM-R."""

    started = time.perf_counter()

    logger.info("Loading shared XLM-R...")

    architecture_class = load_original_architecture()

    config = AutoConfig.from_pretrained(
        str(LINGUISTIC_ENCODER_CONFIG),
        local_files_only=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        str(LINGUISTIC_TOKENIZER),
        use_fast=True,
        local_files_only=True,
    )

    if not tokenizer.is_fast:
        raise RuntimeError(
            "A fast tokenizer is required for word alignment."
        )

    # Avoid allocating a full random copy of the model.
    with init_empty_weights(include_buffers=False):

        encoder = AutoModel.from_config(
            config,
            add_pooling_layer=False,
        )

        model = architecture_class(encoder)

    state_dict = load_file(
        str(LINGUISTIC_WEIGHTS),
        device="cpu",
    )

    model.load_state_dict(
        state_dict,
        strict=True,
        assign=True,
    )

    del state_dict
    gc.collect()

    parameters = validate_loaded_model(
        model,
        LINGUISTIC_CONFIG["parameters"],
    )

    model.to(
        device=DEVICE,
        dtype=torch.float32,
    )

    model.requires_grad_(False)
    model.eval()

    elapsed = time.perf_counter() - started

    logger.info(
        "XLM-R loaded: %s parameters in %.2f seconds",
        f"{parameters:,}",
        elapsed,
    )

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        parameters=parameters,
        loading_seconds=elapsed,
    )


def load_generative_model():
    """Restore the original shared mT5."""

    started = time.perf_counter()

    logger.info("Loading shared mT5...")

    tokenizer = AutoTokenizer.from_pretrained(
        str(GENERATIVE_MODEL_DIR),
        use_fast=True,
        local_files_only=True,
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        str(GENERATIVE_MODEL_DIR),
        local_files_only=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        **GENERATIVE_CONFIG.get("loading_overrides", {}),
    )

    parameters = validate_loaded_model(
        model,
        GENERATIVE_CONFIG["parameters"],
    )

    # Preserve the previously verified loading behaviour.
    # Do not forcibly tie the input and output embeddings.

    model.to(DEVICE)

    model.gradient_checkpointing_disable()
    model.config.use_cache = True

    model.requires_grad_(False)
    model.eval()

    elapsed = time.perf_counter() - started

    logger.info(
        "mT5 loaded: %s parameters in %.2f seconds",
        f"{parameters:,}",
        elapsed,
    )

    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        parameters=parameters,
        loading_seconds=elapsed,
    )


class ModelManager:
    """Manage model reuse and sequential loading."""

    def __init__(self, mode=MODEL_LOADING_MODE):

        if mode not in {"sequential", "persistent"}:
            raise ValueError("Invalid model loading mode.")

        self.mode = mode

        self._linguistic = None
        self._generative = None

        self.lock = threading.RLock()

    def get_linguistic(self):

        with self.lock:

            if self._linguistic is None:

                if self.mode == "sequential":
                    self.release_generative()

                self._linguistic = load_linguistic_model()

            return self._linguistic

    def get_generative(self):

        with self.lock:

            if self._generative is None:

                if self.mode == "sequential":
                    self.release_linguistic()

                self._generative = load_generative_model()

            return self._generative

    def release_linguistic(self):

        with self.lock:

            if self._linguistic is not None:

                self._linguistic = None
                gc.collect()

                logger.info("Linguistic model released.")

    def release_generative(self):

        with self.lock:

            if self._generative is not None:

                self._generative = None
                gc.collect()

                logger.info("Generative model released.")

    def release_all(self):

        with self.lock:

            self.release_linguistic()
            self.release_generative()

    def status(self):

        with self.lock:

            return {
                "mode": self.mode,
                "device": DEVICE,
                "linguistic_loaded": (
                    self._linguistic is not None
                ),
                "generative_loaded": (
                    self._generative is not None
                ),
            }


# Shared application-wide manager.
model_manager = ModelManager()
