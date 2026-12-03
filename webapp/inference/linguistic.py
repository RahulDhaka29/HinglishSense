
"""Four-task linguistic inference."""

from collections import Counter

import torch

from webapp.config import (
    DEVICE,
    LABEL_MAPPINGS,
    LANGUAGE_NAMES,
    LINGUISTIC_MAX_LENGTH,
    NER_NON_ENTITY_LABEL,
)

from webapp.inference.preprocessing import (
    segment_words,
    prepare_linguistic_inputs,
    InputValidationError,
)


def decode_label(task, label_id):

    return LABEL_MAPPINGS[task]["id2label"][
        str(int(label_id))
    ]


def decode_logits(logits, task):

    if not torch.isfinite(logits).all():
        raise RuntimeError(
            f"Non-finite logits produced for {task}."
        )

    probabilities = torch.softmax(
        logits.float(),
        dim=-1,
    )

    scores, ids = probabilities.max(dim=-1)

    labels = [
        decode_label(task, label_id)
        for label_id in ids.cpu().tolist()
    ]

    confidences = [
        round(float(score), 6)
        for score in scores.cpu().tolist()
    ]

    return labels, confidences


def build_language_distribution(tokens):

    counts = Counter(
        token["LID"]["label"]
        for token in tokens
        if "LID" in token
    )

    total = sum(counts.values())

    return [
        {
            "label": label,
            "language": LANGUAGE_NAMES[label],
            "count": counts[label],
            "percentage": round(
                100 * counts[label] / total, 2
            ) if total else 0.0,
        }
        for label in ("hi", "en", "ot")
    ]


def build_entity_spans(text, tokens):
    """
    Group adjacent words with the same entity type.

    The original model uses flat token labels,
    not BIO span labels. Span grouping is heuristic.
    """

    entities = []
    current = None

    for token in tokens:

        prediction = token.get("NER")

        if (
            prediction is None
            or prediction["label"] == NER_NON_ENTITY_LABEL
        ):

            if current is not None:
                entities.append(current)
                current = None

            continue

        entity_type = prediction["label"]

        if (
            current is not None
            and current["type"] == entity_type
            and current["token_indices"][-1] + 1
                == token["index"]
        ):

            current["end"] = token["end"]

            current["token_indices"].append(
                token["index"]
            )

            current["scores"].append(
                prediction["confidence"]
            )

        else:

            if current is not None:
                entities.append(current)

            current = {
                "type": entity_type,
                "start": token["start"],
                "end": token["end"],
                "token_indices": [token["index"]],
                "scores": [prediction["confidence"]],
            }

    if current is not None:
        entities.append(current)

    for entity in entities:

        entity["text"] = text[
            entity["start"]:entity["end"]
        ]

        scores = entity.pop("scores")

        entity["confidence"] = round(
            sum(scores) / len(scores), 6
        )

    return entities


@torch.inference_mode()
def analyze_linguistic(
    text,
    tasks,
    bundle,
):

    model = bundle.model
    tokenizer = bundle.tokenizer

    words = segment_words(text)

    tokens = [
        word.copy() for word in words
    ]

    token_tasks = [
        task for task in tasks
        if task in {"LID", "POS", "NER"}
    ]

    results = {}

    prepared = None
    hidden = None
    input_ids = None
    attention_mask = None

    # Shared forward pass for token classification.
    if token_tasks:

        prepared = prepare_linguistic_inputs(
            tokenizer,
            words,
        )

        input_ids = torch.tensor(
            [prepared["input_ids"]],
            dtype=torch.long,
            device=DEVICE,
        )

        attention_mask = torch.tensor(
            [prepared["attention_mask"]],
            dtype=torch.long,
            device=DEVICE,
        )

        hidden = model.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        ).last_hidden_state

        positions = prepared["first_positions"]

        for task in token_tasks:

            logits = model.token_heads[task](
                model.dropout(hidden)
            )

            word_logits = logits[0, positions, :]

            labels, confidences = decode_logits(
                word_logits,
                task,
            )

            for token, label, confidence in zip(
                tokens,
                labels,
                confidences,
            ):

                token[task] = {
                    "label": label,
                    "confidence": confidence,
                }

    # Sentence-level matrix language classification.
    if "MLI" in tasks:

        sentence_inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=False,
            verbose=False,
        )

        sentence_inputs = {
            key: value.to(DEVICE)
            for key, value in sentence_inputs.items()
            if key in {"input_ids", "attention_mask"}
        }

        if (
            sentence_inputs["input_ids"].shape[1]
            > LINGUISTIC_MAX_LENGTH
        ):
            raise InputValidationError(
                "Input exceeds the matrix-language "
                "classification token limit."
            )

        can_reuse = (
            hidden is not None
            and torch.equal(
                input_ids,
                sentence_inputs["input_ids"],
            )
            and torch.equal(
                attention_mask,
                sentence_inputs["attention_mask"],
            )
        )

        if can_reuse:

            mli_logits = model.mli_head(
                hidden[:, 0, :]
            )

        else:

            mli_logits = model(
                input_ids=sentence_inputs["input_ids"],
                attention_mask=sentence_inputs[
                    "attention_mask"
                ],
                task="MLI",
            )

        labels, confidences = decode_logits(
            mli_logits,
            "MLI",
        )

        results["matrix_language"] = {
            "label": labels[0],
            "language": LANGUAGE_NAMES[labels[0]],
            "confidence": confidences[0],
        }

        results["mli_encoder_reused"] = can_reuse

    results["tokens"] = tokens

    if "LID" in tasks:

        results["language_distribution"] = (
            build_language_distribution(tokens)
        )

    if "NER" in tasks:

        results["entities"] = build_entity_spans(
            text,
            tokens,
        )

    if prepared is not None:

        results["subword_count"] = (
            prepared["subword_count"]
        )

        results["recovered_word_indices"] = (
            prepared["recovered_word_indices"]
        )

    return results
