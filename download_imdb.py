"""
Scarica il dataset IMDB 50K Movie Reviews (50.000 recensioni: 25k train + 25k test)
da HuggingFace (`stanfordnlp/imdb`) e lo salva nel formato standard Kaggle
`IMDB Dataset.csv` con colonne `review` e `sentiment` (`positive` / `negative`).
"""

from pathlib import Path
import pandas as pd
from datasets import load_dataset

OUTPUT_PATH = Path(__file__).resolve().parent / "IMDB Dataset.csv"


def main() -> None:
    if OUTPUT_PATH.exists():
        print(f"File già presente: {OUTPUT_PATH}")
        return

    print("Download del dataset stanfordnlp/imdb (50.000 recensioni) in corso...")
    ds = load_dataset("stanfordnlp/imdb")

    records = []
    for split_name in ("train", "test"):
        split = ds[split_name]
        for text, label in zip(split["text"], split["label"]):
            records.append(
                {
                    "review": text,
                    "sentiment": "positive" if int(label) == 1 else "negative",
                }
            )

    df = pd.DataFrame(records)
    # Mescola in modo riproducibile come nel CSV Kaggle originale
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"Salvato {OUTPUT_PATH.name}: {len(df)} righe.")
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    main()
