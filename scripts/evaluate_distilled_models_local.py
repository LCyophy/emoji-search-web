from pathlib import Path

import evaluate_distilled_models as implementation


def main() -> None:
    cache = Path(__file__).resolve().parents[1] / "artifacts" / "model-cache"
    qwen = next((cache / "models--Qwen--Qwen3-Embedding-4B" / "snapshots").iterdir())
    bge = next((cache / "models--BAAI--bge-small-zh-v1.5" / "snapshots").iterdir())
    implementation.QWEN_ID = str(qwen)
    implementation.BASE_ID = str(bge)
    implementation.main()


if __name__ == "__main__":
    main()
