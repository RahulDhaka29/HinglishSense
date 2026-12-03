
"""Local smoke tests for HinglishSense."""

import argparse
import json
import logging
import time

from webapp.inference.preprocessing import (
    normalize_text,
    segment_words,
    detect_script,
    validate_tasks,
    InputValidationError,
)


def test_preprocessing():

    examples = [
        (
            "Aaj main college ja raha hoon.",
            "latin",
        ),
        (
            "आज मैं college जा रहा हूँ।",
            "mixed",
        ),
        (
            "आज मैं पढ़ाई कर रहा हूँ।",
            "devanagari",
        ),
        (
            "@user #Hinglish 😊",
            "latin",
        ),
    ]

    for text, expected_script in examples:

        normalized = normalize_text(text)

        words = segment_words(normalized)

        script = detect_script(normalized)

        assert script == expected_script

        for word in words:

            assert normalized[
                word["start"]:word["end"]
            ] == word["text"]

        print("Input:", normalized)
        print("Script:", script)
        print("Tokens:", [
            word["text"] for word in words
        ])

        print("Preprocessing: PASS\n")

    assert validate_tasks(
        ["lid", "NER", "lid"]
    ) == ["LID", "NER"]

    for invalid in ("", "   "):

        try:
            normalize_text(invalid)
        except InputValidationError:
            pass
        else:
            raise AssertionError(
                "Empty input was not rejected."
            )


def run_inference_test(component):

    import psutil

    from webapp.inference.engine import engine

    process = psutil.Process()

    if component == "linguistic":

        text = (
            "आज Priya Delhi में एक AI conference "
            "attend करने गई है।"
        )

        tasks = ["LID", "MLI", "POS", "NER"]

    elif component == "generative":

        text = (
            "आज मैं college जा रहा हूँ।"
        )

        tasks = ["MT", "TN"]

    elif component == "all":

        text = (
            "आज मैं college जा रहा हूँ।"
        )

        tasks = [
            "LID", "MLI", "POS",
            "NER", "MT", "TN",
        ]

    else:

        raise ValueError("Unknown test component.")

    started = time.perf_counter()

    try:

        result = engine.analyze(
            text,
            tasks=tasks,
        )

        assert result["status"] == "success"

        if any(
            task in tasks
            for task in ["LID", "POS", "NER"]
        ):

            tokens = result["linguistic"]["tokens"]

            assert len(tokens) == len(
                segment_words(text)
            )

            for token in tokens:

                for task in ["LID", "POS", "NER"]:

                    if task in tasks:

                        assert task in token

                        assert (
                            0 <= token[task]["confidence"]
                            <= 1
                        )

        if "MLI" in tasks:

            assert result["linguistic"][
                "matrix_language"
            ]["label"] in {"hi", "en"}

        for task in ["MT", "TN"]:

            if task in tasks:

                assert task in result["generative"]

                assert result["generative"][task]["text"]

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )

        print("\n" + "=" * 65)

        print(
            "Elapsed seconds:",
            round(
                time.perf_counter() - started,
                2,
            ),
        )

        print(
            "Process RAM:",
            round(
                process.memory_info().rss / 1024**3,
                3,
            ),
            "GiB",
        )

        print(
            "Available system RAM:",
            round(
                psutil.virtual_memory().available
                / 1024**3,
                3,
            ),
            "GiB",
        )

        print(
            f"{component.upper()} inference: PASS"
        )

    finally:

        engine.release_models()


def main():

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--component",
        choices=[
            "preprocessing",
            "linguistic",
            "generative",
            "all",
        ],
        default="preprocessing",
    )

    args = parser.parse_args()

    if args.component == "preprocessing":

        test_preprocessing()

    else:

        run_inference_test(args.component)


if __name__ == "__main__":
    main()
