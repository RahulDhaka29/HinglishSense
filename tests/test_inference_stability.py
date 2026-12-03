
"""Repeated inference and memory stability testing."""

import gc
import json
import time

import psutil

from webapp.app import app


process = psutil.Process()

app.config["TESTING"] = True

client = app.test_client()


TEST_CASES = [
    {
        "name": "Language identification only",
        "text": "Aaj mera exam hai.",
        "tasks": ["LID"],
    },
    {
        "name": "Matrix language only",
        "text": "I think mujhe ab jaana chahiye.",
        "tasks": ["MLI"],
    },
    {
        "name": "POS tagging only",
        "text": "Main kal college jaunga.",
        "tasks": ["POS"],
    },
    {
        "name": "NER only",
        "text": "Aman kal Delhi mein Google jayega.",
        "tasks": ["NER"],
    },
    {
        "name": "Translation only",
        "text": "आज मैं college जा रहा हूँ।",
        "tasks": ["MT"],
    },
    {
        "name": "Normalisation only",
        "text": "muje coding bhot psnd h",
        "tasks": ["TN"],
    },
    {
        "name": "All six tasks",
        "text": "आज Priya Delhi जा रही है।",
        "tasks": [
            "LID", "MLI", "POS",
            "NER", "MT", "TN",
        ],
    },
    {
        "name": "Roman-script input",
        "text": "Aaj main college mein padh raha hoon.",
        "tasks": [
            "LID", "MLI", "POS",
            "NER", "MT", "TN",
        ],
    },
    {
        "name": "Special characters",
        "text": "@user #Hinglish 😊",
        "tasks": ["LID", "POS", "NER"],
    },
    {
        "name": "Single word",
        "text": "Delhi",
        "tasks": ["LID", "MLI", "POS", "NER"],
    },
]


def memory_status():

    return {
        "process_ram_gib": round(
            process.memory_info().rss / 1024**3, 3
        ),
        "available_ram_gib": round(
            psutil.virtual_memory().available / 1024**3,
            3,
        ),
    }


def verify_response(data, case):

    assert data["status"] == "success"

    tasks = case["tasks"]

    assert set(data["requested_tasks"]) == set(tasks)

    linguistic = data["linguistic"]
    generative = data["generative"]

    for task in ["LID", "POS", "NER"]:

        if task in tasks:

            assert linguistic["tokens"]

            for token in linguistic["tokens"]:

                assert task in token

                assert (
                    0 <= token[task]["confidence"] <= 1
                )

    if "MLI" in tasks:

        assert linguistic[
            "matrix_language"
        ]["label"] in {"hi", "en"}

    for task in ["MT", "TN"]:

        if task in tasks:

            assert task in generative
            assert isinstance(
                generative[task]["text"], str
            )
            assert generative[task]["text"].strip()

    status = data["model_status"]

    if status["mode"] == "sequential":

        assert not (
            status["linguistic_loaded"]
            and status["generative_loaded"]
        )


def main():

    results = []

    print("=" * 70)
    print("HINGLISHSENSE - INFERENCE STABILITY")
    print("=" * 70)

    print("Initial memory:", memory_status())

    try:

        for index, case in enumerate(
            TEST_CASES, start=1
        ):

            started = time.perf_counter()

            record = {
                "test": index,
                "name": case["name"],
                "tasks": case["tasks"],
            }

            try:

                response = client.post(
                    "/api/analyze",
                    json={
                        "text": case["text"],
                        "tasks": case["tasks"],
                    },
                )

                data = response.get_json()

                record["http_status"] = (
                    response.status_code
                )

                assert response.status_code == 200, data

                verify_response(data, case)

                record["status"] = "PASS"

                record["model_status"] = (
                    data["model_status"]
                )

            except Exception as error:

                record["status"] = "FAIL"
                record["error"] = str(error)

            gc.collect()

            record["seconds"] = round(
                time.perf_counter() - started, 3
            )

            record.update(memory_status())

            results.append(record)

            print(
                f"[{record['status']}] "
                f"{index:02d}. {case['name']} | "
                f"{record['seconds']} s | "
                f"RAM: {record['process_ram_gib']} GiB | "
                f"Available: "
                f"{record['available_ram_gib']} GiB"
            )

    finally:

        from webapp.inference.engine import engine

        engine.release_models()

        gc.collect()

    print("\n" + "=" * 70)

    passed = sum(
        row["status"] == "PASS"
        for row in results
    )

    print(f"Passed: {passed}/{len(TEST_CASES)}")

    print("Final memory:", memory_status())

    print("=" * 70)

    print(json.dumps(
        results,
        ensure_ascii=False,
        indent=2,
    ))

    if passed != len(TEST_CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
