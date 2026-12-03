
"""Restore and verify HinglishSense deployment weights."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

REPO_ID = "Rahul2909/HinglishSense-Models"

REVISION = "f0472cdd274715fa572f15881db052ffa66b3d47"

MODEL_FILES = [
    "models/linguistic/model.safetensors",
    "models/generative/model.safetensors",
]

CHECKSUM_PATH = (
    ARTIFACT_ROOT / "deployment_checksums.json"
)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def find_checksum_records(node):

    records = {}

    if isinstance(node, list):

        for item in node:
            records.update(
                find_checksum_records(item)
            )

    elif isinstance(node, dict):

        path = (
            node.get("relative_path")
            or node.get("path")
            or node.get("file")
            or node.get("filename")
        )

        checksum = node.get("sha256")

        if isinstance(path, str) and isinstance(
            checksum, str
        ):
            records[path.replace("\\", "/")] = checksum

        for key, value in node.items():

            if isinstance(value, (dict, list)):

                records.update(
                    find_checksum_records(value)
                )

                if isinstance(value, dict):
                    checksum = value.get("sha256")

                    if isinstance(checksum, str):
                        records[
                            key.replace("\\", "/")
                        ] = checksum

            elif (
                isinstance(value, str)
                and len(value) == 64
                and all(
                    c in "0123456789abcdefABCDEF"
                    for c in value
                )
            ):
                records[
                    key.replace("\\", "/")
                ] = value

    return records


def load_expected_checksums():

    with CHECKSUM_PATH.open(
        "r", encoding="utf-8"
    ) as file:

        records = find_checksum_records(
            json.load(file)
        )

    expected = {}

    for relative_path in MODEL_FILES:

        matches = {
            value.lower()
            for path, value in records.items()
            if path == relative_path
            or path.endswith("/" + relative_path)
        }

        if len(matches) != 1:

            raise RuntimeError(
                f"Missing or ambiguous checksum: "
                f"{relative_path}"
            )

        expected[relative_path] = matches.pop()

    return expected


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--verify-only",
        action="store_true",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("HINGLISHSENSE - MODEL RESTORATION")
    print("=" * 65)

    print("Repository:", REPO_ID)
    print("Revision:", REVISION)

    expected = load_expected_checksums()

    token = os.getenv("HF_TOKEN")

    for relative_path in MODEL_FILES:

        destination = (
            ARTIFACT_ROOT / relative_path
        )

        print("\nModel:", relative_path)

        if destination.is_file():

            actual = sha256_file(destination)

            if actual == expected[relative_path]:

                print("[PASS] Existing weights verified.")
                continue

        if args.verify_only:

            raise RuntimeError(
                f"Local verification failed: "
                f"{relative_path}"
            )

        if not token:

            raise RuntimeError(
                "HF_TOKEN environment variable is missing."
            )

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Keep the temporary download cache outside
        # the application deployment directory.
        with tempfile.TemporaryDirectory(
            prefix="hinglishsense-model-"
        ) as cache_dir:

            downloaded = hf_hub_download(
                repo_id=REPO_ID,
                filename=relative_path,
                revision=REVISION,
                repo_type="model",
                token=token,
                cache_dir=cache_dir,
            )

            temporary = destination.with_suffix(
                ".safetensors.partial"
            )

            shutil.copyfile(
                downloaded,
                temporary,
            )

            actual = sha256_file(temporary)

            if actual != expected[relative_path]:

                temporary.unlink(missing_ok=True)

                raise RuntimeError(
                    f"Checksum mismatch: {relative_path}"
                )

            temporary.replace(destination)

        print("[PASS] Downloaded weights verified.")

        print(
            "Size GiB:",
            round(
                destination.stat().st_size / 1024**3,
                3,
            ),
        )

    print("\n" + "=" * 65)
    print("MODEL RESTORATION: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
