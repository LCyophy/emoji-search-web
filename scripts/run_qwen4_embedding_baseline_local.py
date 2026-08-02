from pathlib import Path

import run_qwen4_embedding_baseline as implementation


def main() -> None:
    cache = Path(__file__).resolve().parents[1] / "artifacts" / "model-cache"
    snapshot = next((cache / "models--Qwen--Qwen3-Embedding-4B" / "snapshots").iterdir())
    implementation.MODEL_ID = str(snapshot)
    implementation.main()


if __name__ == "__main__":
    main()
