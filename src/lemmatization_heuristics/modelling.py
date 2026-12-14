import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Any, TypedDict, cast
from lemmatization_heuristics.lemmatize_rules import LemmatizeRule
from copy import deepcopy

class ConditionType(TypedDict):
    condition: str
    rule: LemmatizeRule
    rule_id: int
    coverage: float
    uniq_support: int
    total_support: int



class BaseRuleModel:

    def __init__(
        self,
        X_cols: list[str],
        y_col: str,
        min_uniq_support: int,
        min_total_support: int,
        id2rules: dict[int, LemmatizeRule],
        **kwargs: Any,
    ):

        self._col2rules: dict[str, list[ConditionType]] | None = dict()
        self.id2rules = id2rules

        self.X_cols = X_cols
        self.y_col = y_col

        self.min_uniq_support = min_uniq_support
        self.min_total_support = min_total_support


    @property
    def col2rules(self):
        if self._col2rules is None:
            raise RuntimeError(f"access to col2rules forbidden after from_json")
        return self._col2rules

    @col2rules.setter
    def col2rules(self, val):
        assert isinstance(val, dict)
        self._col2rules = val

    def _get_one_column_for_fit(self, df: pd.DataFrame, x_col: str) -> list[ConditionType]:

        assert self.y_col in df.columns
        assert "n" in df.columns
        assert x_col in df.columns

        rules = []

        # find rules
        for name, group in df.groupby(x_col):
            rule_counts = group[self.y_col].value_counts()
            total = rule_counts.sum()

            top_rule  = rule_counts.index[0]
            top_count = rule_counts.iloc[0]
            coverage  = top_count / total

            ## TODO: сделать параметром
            if coverage < 1: continue  # все неоднозначные случаи сразу скип

            # проверки
            if self.min_uniq_support is not None:
                uniq_support = group.shape[0]
                if uniq_support < self.min_uniq_support: continue

            if self.min_total_support is not None:
                total_support = int(group["n"].sum())
                if total_support < self.min_total_support: continue

            cur_result: ConditionType = {
                "condition": str(name),
                "rule_id": int(top_rule),
                "rule": self.id2rules[int(top_rule)],
                "coverage": float(coverage),
                "uniq_support": uniq_support,
                "total_support": total_support
            }

            rules.append(cur_result)

        return rules

    def to_dict_obj(self) -> dict[str, Any]:
        """
        Prepares 
        """
        result = deepcopy(self.__dict__)
        col2rules:dict[str, list[ConditionType]]  = result["_col2rules"]
        new_col2rules: dict[str, list[ConditionType]] = {k: list() for k in col2rules}
        for col, rules in col2rules.items():
            for rule in rules:
                new_rule = deepcopy(rule)
                new_rule["rule"] = new_rule["rule"].to_dict()
                new_col2rules[col].append(new_rule)

        del result["_col2rules"]
        result["col2rules"] = new_col2rules

        del result["id2rules"]

        return result

    def dump_json(self, path: str | Path) -> None:
        dict_obj = self.to_dict_obj()
        with open(path, "w", encoding="utf-8") as file:
            json.dump(dict_obj, file, ensure_ascii=False, indent=4)

    @classmethod
    def from_json(cls, path: str | Path) -> "BaseRuleModel":
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        rule_model_obj = cls(**data)  # загружает параметры, игнорирует col2rules

        col2rules: dict[str, list[ConditionType]]= data["col2rules"]
        new_col2rules: dict[str, list[ConditionType]] = {k: list() for k in col2rules}

        for col, rules in col2rules.items():
            for rule_args in rules:
                rule_args["rule"] = LemmatizeRule(**rule_args["rule"])
                new_col2rules[col].append(rule_args)

        rule_model_obj.col2rules = new_col2rules
        return rule_model_obj

    def __call__(
        self,
        word: str,
        verbose: bool = False
    ) -> str | None:
        raise NotImplementedError


## --- Построение модели G: подбор правил на графемах --- ##

class G_RuleModel(BaseRuleModel):
    
    def fit(
        self,
        df: pd.DataFrame,  # колонки с суффиксами + n
    ) -> None:

        ## sequential covering: на каждом шаге отбросим случаи с coverage=100%
        for col in self.X_cols:
            cur_rules = self._get_one_column_for_fit(df, col)
            self.col2rules[col] = cur_rules

            # construct mask
            mask = np.ones(len(df), dtype=bool)
            for rule in cur_rules:
                mask &= df[col] != rule["condition"]

            df = df[mask]

        self.col2rules = {
            k: sorted(
                val,
                key = lambda elem: (elem["uniq_support"], elem["total_support"], elem["coverage"], elem["condition"]),
                reverse=True
            )
            for k, val in self.col2rules.items()
        }

    # TODO: кодировать правила в виде автомата?
    def __call__(
        self,
        word: str,
        verbose: bool = False
    ) -> str | None:
        for i in range(1, 5):
            col = f"suf{i}ch"
            rules = self.col2rules.get(col)
            if rules is None: continue
            for rule in rules:
                condition = rule["condition"]

                if len(word) >= i and len(condition) < i: continue
                if word.endswith(condition) and len(word) >= len(condition) :
                    if verbose: print(col, rule)
                    return rule["rule"](word)
        return None
