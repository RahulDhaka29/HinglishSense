
"""Raw-text preprocessing and input validation."""

import re
import unicodedata
from collections import Counter

import regex

from webapp.config import (
    MAX_INPUT_CHARACTERS,
    SUPPORTED_TASKS,
    LINGUISTIC_MAX_LENGTH,
)


class InputValidationError(ValueError):
    """Raised when user input cannot be safely processed."""


def normalize_text(text):

    if not isinstance(text, str):
        raise InputValidationError(
            "Input must be a text string."
        )

    if len(text) > MAX_INPUT_CHARACTERS:
        raise InputValidationError(
            f"Input exceeds the "
            f"{MAX_INPUT_CHARACTERS}-character limit."
        )

    text = unicodedata.normalize("NFC", text)
    text = " ".join(text.split())

    if not text:
        raise InputValidationError(
            "Please enter some text to analyse."
        )

    return text


def validate_tasks(tasks=None):

    if tasks is None:
        return list(SUPPORTED_TASKS)

    if not isinstance(tasks, (list, tuple)):
        raise InputValidationError(
            "Tasks must be provided as a list."
        )

    if not all(isinstance(task, str) for task in tasks):
        raise InputValidationError(
            "All task names must be strings."
        )

    tasks = list(dict.fromkeys(
        task.strip().upper() for task in tasks
    ))

    if not tasks:
        raise InputValidationError(
            "Select at least one NLP task."
        )

    invalid = [
        task for task in tasks
        if task not in SUPPORTED_TASKS
    ]

    if invalid:
        raise InputValidationError(
            f"Unsupported tasks: {', '.join(invalid)}"
        )

    return tasks


def detect_script(text):

    devanagari = bool(
        regex.search(r"\p{Script=Devanagari}", text)
    )

    latin = bool(
        regex.search(r"\p{Script=Latin}", text)
    )

    if devanagari and latin:
        return "mixed"

    if devanagari:
        return "devanagari"

    if latin:
        return "latin"

    return "other"


def get_script_statistics(text):

    counts = Counter()

    for character in text:

        if character.isspace():
            continue

        if regex.fullmatch(
            r"\p{Script=Devanagari}",
            character,
        ):
            counts["devanagari"] += 1

        elif regex.fullmatch(
            r"\p{Script=Latin}",
            character,
        ):
            counts["latin"] += 1

        else:
            counts["other"] += 1

    total = sum(counts.values())

    return {
        name: {
            "count": counts[name],
            "percentage": round(
                100 * counts[name] / total, 2
            ) if total else 0.0,
        }
        for name in (
            "devanagari",
            "latin",
            "other",
        )
    }


def segment_words(text):
    """
    Initial application segmentation policy.

    Preserve whitespace-delimited words, punctuation,
    hashtags, mentions and Devanagari combining marks.
    """

    return [
        {
            "index": index,
            "text": match.group(),
            "start": match.start(),
            "end": match.end(),
        }
        for index, match in enumerate(
            re.finditer(r"\S+", text)
        )
    ]


def prepare_linguistic_inputs(tokenizer, words):
    """
    Tokenize pre-segmented words and identify their
    first subword positions.
    """

    word_texts = [
        word["text"] for word in words
    ]

    model_words = word_texts.copy()

    encoded = tokenizer(
        model_words,
        is_split_into_words=True,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=True,
        verbose=False,
    )

    word_ids = encoded.word_ids()

    covered = {
        idx for idx in word_ids
        if idx is not None
    }

    missing = sorted(
        set(range(len(model_words))) - covered
    )

    # Preserve missing-word positions using UNK.
    if missing:

        if tokenizer.unk_token is None:
            raise InputValidationError(
                "Some input words cannot be tokenized."
            )

        for index in missing:
            model_words[index] = tokenizer.unk_token

        encoded = tokenizer(
            model_words,
            is_split_into_words=True,
            add_special_tokens=True,
            truncation=False,
            return_attention_mask=True,
            verbose=False,
        )

        word_ids = encoded.word_ids()

    first_positions = {}

    for position, word_id in enumerate(word_ids):

        if word_id is not None:

            if word_id not in first_positions:
                first_positions[word_id] = position

    if len(first_positions) != len(words):
        raise InputValidationError(
            "Unable to preserve all source word positions."
        )

    token_count = len(encoded["input_ids"])

    if token_count > LINGUISTIC_MAX_LENGTH:
        raise InputValidationError(
            f"Linguistic input contains {token_count} "
            f"subword tokens. The maximum supported "
            f"length is {LINGUISTIC_MAX_LENGTH}. "
            f"Please shorten your input."
        )

    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "first_positions": [
            first_positions[i]
            for i in range(len(words))
        ],
        "subword_count": token_count,
        "recovered_word_indices": missing,
    }


def describe_input(text):

    words = segment_words(text)

    return {
        "text": text,
        "character_count": len(text),
        "word_count": len(words),
        "script": detect_script(text),
        "script_distribution": get_script_statistics(text),
        "words": words,
    }
