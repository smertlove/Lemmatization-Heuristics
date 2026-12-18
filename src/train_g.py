from pathlib import Path
from tqdm import tqdm

from lemmatization_heuristics.utils import load_df
from lemmatization_heuristics.lemmatize_rules import (
    LemmatizeRule,
    predict_lemmatize_rule,
)
from lemmatization_heuristics.modelling import G_RuleModel


def main():
    data_path = Path(
        "/mnt/data_storage/datasets/generative_lemmatization_datasets/csvs"
    )

    # в test берем dev сплит чтобы в замерах финального пайплайна на настоящем test сплите в других работах не было утечки
    df_train = load_df(
        data_path / "train.csv", dedup=True, drop_hapax=True, form_lemma_normalize=True
    )
    df_test = load_df(
        data_path / "dev.csv", dedup=True, drop_hapax=True, form_lemma_normalize=True
    )

    df_train = df_train.drop(["subset", "filename"], axis=1)
    df_test = df_test.drop(["subset", "filename"], axis=1)

    # у теста и трейна есть пересечения (высокочастотные слова и пунктуация).
    # поэтому из test дополнитлеьно уберем то что есть в train

    key_train = df_train["form"]
    key_test = df_test["form"]

    mask = key_test.isin(key_train)
    df_test = df_test[~mask]

    tqdm.pandas(desc="Подготовка правил лемматизации")
    for df in (df_train, df_test):
        df["lemmatization_rule"] = df.progress_apply(
            lambda row: predict_lemmatize_rule(row["form"], row["lemma"]), axis=1
        )

    unique_rules = set(df_train["lemmatization_rule"].unique())
    print(f"Found {len(unique_rules)} unique lemmatization rules")

    def _sort_rules(rules: list[LemmatizeRule]):
        return sorted(
            rules,
            key=lambda r: (
                r.cut_prefix,
                r.cut_suffix,
                r.append_suffix,
                r.prereform_normalization,
            ),
        )

    id2rule: dict[int, LemmatizeRule] = {
        i: rule for i, rule in enumerate(_sort_rules(unique_rules))
    }
    rule2id = {rule: i for i, rule in id2rule.items()}

    for df in (df_train, df_test):
        df["rule_id"] = df["lemmatization_rule"].map(rule2id)

    UNDEFINED_RULE_ID = -100
    df_test["rule_id"] = df_test["rule_id"].fillna(UNDEFINED_RULE_ID)
    unkn_test_undefined_rule = df_test[df_test["rule_id"] == UNDEFINED_RULE_ID]
    print(f"{unkn_test_undefined_rule.shape[0]} undefined lemmatization rules in test")

    # в префиксы попадают сравнительные степени на "по", супплетивы и всякая грязь.
    # на "по" надо оставить. супплетивы обработаем в другом месте
    # TODO: убрать удаление правил с "по"
    prefix_rules_ids = [i for i, rule in id2rule.items() if rule.cut_prefix]
    df_train = df_train[~df_train["rule_id"].isin(prefix_rules_ids)]

    for n in range(1, 5):
        colname = f"suf{n}ch"
        df_train[colname] = (
            df_train["form"].str.replace("ё", "е").str.lower().apply(lambda s: s[-n:])
        )

    min_uniq_support = 5
    min_total_support = 100
    G_cols = ["suf1ch", "suf2ch", "suf3ch", "suf4ch"]
    tgt_col = "rule_id"
    G = G_RuleModel(
        X_cols=G_cols,
        y_col=tgt_col,
        min_uniq_support=min_uniq_support,
        min_total_support=min_total_support,
        id2rules=id2rule,
    )

    # Здесь можно не проводить никакую предобработку тк алгоритм одинаково отработает как с повторами так и без
    G_df = df_train[~df_train["pos"].str.contains("SYM|PUNCT", regex=True)][
        G_cols + [tgt_col] + ["n"]
    ]

    G.fit(G_df)
    G.dump_json("./G.json")


if __name__ == "__main__":
    main()
