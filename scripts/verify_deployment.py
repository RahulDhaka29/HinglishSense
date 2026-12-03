
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"

CHECKSUM_PATH = ARTIFACT_ROOT / "deployment_checksums.json"


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(8 * 1024**2):
            digest.update(chunk)

    return digest.hexdigest()


def verify_artifacts():
    with CHECKSUM_PATH.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    passed = 0
    failed = 0
    total_bytes = 0

    print("=" * 75)
    print("HINGLISHSENSE — LOCAL ARTIFACT VERIFICATION")
    print("=" * 75)

    for relative_path, expected in manifest.items():
        path = ARTIFACT_ROOT / relative_path

        if not path.is_file():
            print(f"[MISSING] {relative_path}")
            failed += 1
            continue

        actual_size = path.stat().st_size
        actual_hash = calculate_sha256(path)

        valid = (
            actual_size == expected["size_bytes"]
            and actual_hash == expected["sha256"]
        )

        if valid:
            passed += 1
            total_bytes += actual_size
            print(f"[PASS] {relative_path}")
        else:
            failed += 1
            print(f"[FAIL] {relative_path}")

    print("\n" + "=" * 75)
    print(f"Total artifacts: {len(manifest)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Verified size: {total_bytes / 1024**3:.3f} GiB")

    if failed:
        raise SystemExit("Artifact verification FAILED")

    print("Local deployment artifact integrity: PASS")


if __name__ == "__main__":
    verify_artifacts()
