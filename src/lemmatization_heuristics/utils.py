from pathlib import Path
import pandas as pd
from functools import reduce
from typing import Iterable


def load_df(
    p: str | Path,
    dedup: bool = False,
    drop_hapax: bool = False,
    form_lemma_normalize: bool = False,
    drop_feats: Iterable[str] = (
        "Typo:Yes",
        "Abbr:Yes",
        "Anom:Yes",
    ),  # посмотреть на Anom:Yes
) -> pd.DataFrame:

    df = pd.read_csv(p, sep="\t", index_col=0)

    required = {"form", "pos", "feats", "lemma"}
    missing = required - set(df.columns)
    assert not missing, f"Missing columns: {missing}"

    df = df[df["lemma"] != "_"]

    df["feats"] = df["feats"].fillna(
        "No Feats"
    )  # feats бывают неопределены, это норм. остальные колонки должны быть заполнены.

    print(f"Drop rows with {'; '.join(drop_feats)}")
    per_feat_masks = [
        ~df["feats"].str.contains(feat, na=False, regex=False)
        for feat in drop_feats
        # ]
    ] + [
        ~((df["pos"] == "X") & (df["feats"] != "Foreign:Yes"))
    ]  # 60 строк отборной грязи в трейне.

    mask = reduce(lambda x, y: x & y, per_feat_masks)
    df = df[mask]

    # Это не очень хорошо с методологической точки зрения,
    # однако в конце концов мы будем считать точность LAcc, в которой не не принимается в расчет кейс букв и е/ё
    if form_lemma_normalize:
        df["form"] = df["form"].str.lower()
        df["lemma"] = df["lemma"].str.lower()

        df["form"] = df["form"].str.replace("ё", "е")
        df["lemma"] = df["lemma"].str.replace("ё", "е")

    subset = ["form", "pos", "feats", "lemma"]

    # n — частота словоформы в (очищенном) корпусе; нужна для взвешивания метрик.
    # Считается ПОСЛЕ drop_feats, чтобы не учитывать мусорные разборы.
    print("Count word forms...")
    df["n"] = df.groupby("form")["form"].transform("size")

    if drop_hapax:
        print("Drop hapax legomenon...")
        df = df[df["n"] > 1]

    if dedup:
        print("Deduplicate...")
        df = df.drop_duplicates(subset=subset)

    print("Check for any NaN left...")
    assert not df.isna().values.any(), "DataFrame contains NaN values"

    print("All done!\n")
    return df
