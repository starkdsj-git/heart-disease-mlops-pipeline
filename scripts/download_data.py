from pathlib import Path


def main() -> None:
    message = """
Dataset source: UCI Machine Learning Repository - Heart Disease dataset.

For this assignment submission, the original UCI files are included under data/.
If rebuilding manually, download heart+disease.zip from UCI, extract it into data/,
and use data/processed.cleveland.data as the modelling file.
"""
    Path("data/DATASET_SOURCE.txt").write_text(message.strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
