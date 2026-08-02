from pathlib import Path

import evaluate_chat_qwen as implementation


def main() -> None:
    cache = Path(__file__).resolve().parents[1] / "artifacts" / "model-cache"
    implementation.QWEN_ID = str(next((cache / "models--Qwen--Qwen3-Embedding-4B" / "snapshots").iterdir()))
    implementation.main()


if __name__ == "__main__":
    main()
