
"""Upload HinglishSense model weights to a private repository."""

import hashlib
from pathlib import Path

from huggingface_hub import HfApi
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

api = HfApi()

username = api.whoami()["name"]

REPO_ID = f"{username}/HinglishSense-Models"

MODEL_FILES = [
    "models/linguistic/model.safetensors",
    "models/generative/model.safetensors",
]


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def main():

    print("=" * 65)
    print("HINGLISHSENSE - MODEL UPLOAD")
    print("=" * 65)

    repo = api.repo_info(
        repo_id=REPO_ID,
        repo_type="model",
    )

    if not repo.private:

        raise RuntimeError(
            "Repository must be private."
        )

    print("Repository:", REPO_ID)
    print("Visibility: Private")

    for relative_path in tqdm(
        MODEL_FILES,
        desc="Uploading models",
    ):

        local_path = ARTIFACT_ROOT / relative_path

        if not local_path.is_file():

            raise FileNotFoundError(local_path)

        size_gib = (
            local_path.stat().st_size / 1024**3
        )

        checksum = sha256_file(local_path)

        print("\nFile:", relative_path)
        print(f"Size: {size_gib:.3f} GiB")
        print("SHA256:", checksum)

        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=relative_path,
            repo_id=REPO_ID,
            repo_type="model",
            commit_message=(
                f"Upload verified {relative_path}"
            ),
        )

        print("Upload: COMPLETE")

    remote_files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="model",
    )

    assert all(
        path in remote_files
        for path in MODEL_FILES
    )

    final_info = api.repo_info(
        repo_id=REPO_ID,
        repo_type="model",
    )

    print("\n" + "=" * 65)
    print("MODEL UPLOAD COMPLETE")
    print("=" * 65)

    print("Repository:", REPO_ID)
    print("Revision:", final_info.sha)

    for path in MODEL_FILES:
        print("[PASS]", path)

    print("Visibility: Private")
    print("File presence verification: PASS")


if __name__ == "__main__":
    main()
