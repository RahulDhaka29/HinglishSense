
"""Machine translation and text normalisation."""

import time

import torch

from webapp.config import (
    DEVICE,
    TASK_PREFIXES,
    DECODING_CONFIG,
    GENERATIVE_MAX_SOURCE_LENGTH,
    GENERATIVE_MAX_NEW_TOKENS,
)

from webapp.inference.preprocessing import (
    detect_script,
    InputValidationError,
)


@torch.inference_mode()
def generate_text(
    text,
    task,
    bundle,
):

    if task not in {"MT", "TN"}:
        raise ValueError(
            f"Unsupported generative task: {task}"
        )

    started = time.perf_counter()

    model = bundle.model
    tokenizer = bundle.tokenizer

    source = TASK_PREFIXES[task] + text

    inputs = tokenizer(
        source,
        return_tensors="pt",
        truncation=False,
        verbose=False,
    )

    input_length = inputs["input_ids"].shape[1]

    if input_length > GENERATIVE_MAX_SOURCE_LENGTH:
        raise InputValidationError(
            f"{task} input contains {input_length} "
            f"tokens, including the task prefix. "
            f"The maximum is "
            f"{GENERATIVE_MAX_SOURCE_LENGTH}. "
            f"Please shorten your text."
        )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
        if key in {"input_ids", "attention_mask"}
    }

    generation_options = {
        "max_new_tokens": GENERATIVE_MAX_NEW_TOKENS,
        "do_sample": False,
        "use_cache": True,
        **DECODING_CONFIG[task],
    }

    output = model.generate(
        **inputs,
        **generation_options,
    )

    sequence = output[0].cpu().tolist()

    # Encoder-decoder generation includes a start token.
    generated_ids = sequence[1:]

    eos_id = model.generation_config.eos_token_id

    if isinstance(eos_id, int):
        eos_ids = {eos_id}
    elif eos_id is not None:
        eos_ids = set(eos_id)
    else:
        eos_ids = set()

    eos_generated = any(
        token_id in eos_ids
        for token_id in generated_ids
    )

    prediction = tokenizer.decode(
        sequence,
        skip_special_tokens=True,
    ).strip()

    raw_prediction = tokenizer.decode(
        sequence,
        skip_special_tokens=False,
    )

    generated_count = len(generated_ids)

    limit_reached = (
        not eos_generated
        and generated_count
            >= GENERATIVE_MAX_NEW_TOKENS
    )

    warnings = []

    if not prediction:

        warnings.append(
            "The model produced an empty output."
        )

    if limit_reached:

        warnings.append(
            "The generation limit was reached. "
            "The output may be incomplete."
        )

    if "<extra_id_" in raw_prediction:

        warnings.append(
            "Unexpected sentinel tokens were generated."
        )

    if task == "MT":

        warnings.append(
            "Experimental translation: output may "
            "contain semantic errors."
        )

        if detect_script(text) == "latin":

            warnings.append(
                "Roman-script Hindi translation is "
                "particularly unreliable in this model. "
                "English-only input is also possible; "
                "Latin script alone does not identify "
                "the input language."
            )

    return {
        "task": task,
        "text": prediction,
        "source_tokens": input_length,
        "generated_tokens": generated_count,
        "eos_generated": eos_generated,
        "generation_limit_reached": limit_reached,
        "processing_seconds": round(
            time.perf_counter() - started, 4
        ),
        "warnings": warnings,
    }
