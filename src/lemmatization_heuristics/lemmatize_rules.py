import attrs
from enum import Enum, auto
from os.path import commonprefix
from lemmatization_heuristics.prereform_normalization import (
    NaivePrereformNormalizer,
    Prereform2ModernNormalizer,
)
from typing import Any


class PrereformNormalization(Enum):
    NONE = auto()  # no normalization
    NAIVE = auto()  # NaivePrereformNormalizer
    P2M = auto()  # Prereform2ModernNormalizer


FLAG2NORMALIZE = {
    PrereformNormalization.NAIVE: NaivePrereformNormalizer().normalize,
    PrereformNormalization.P2M: Prereform2ModernNormalizer().normalize,
}


# from https://github.com/DanAnastasyev/GramEval2020/blob/master/solution/train/lemmatize_helper.py
# rewritten with attrs
# lower capitalize upper are removed
@attrs.define(frozen=True)
class LemmatizeRule(object):
    cut_prefix: int = 0
    cut_suffix: int = 0
    append_suffix: str = ""
    prereform_normalization: PrereformNormalization = attrs.field(
        default=PrereformNormalization.NONE,
        converter=lambda val: (
            PrereformNormalization[val] if isinstance(val, str) else val
        ),
    )

    def to_dict(self) -> dict[str, Any]:
        result = attrs.asdict(self)
        result["prereform_normalization"] = self.prereform_normalization.name
        return result

    def __call__(self, word: str) -> str:

        word = word.lower().replace("ё", "е")

        if self.prereform_normalization != PrereformNormalization.NONE:
            f = FLAG2NORMALIZE[self.prereform_normalization]
            word = FLAG2NORMALIZE[self.prereform_normalization](word)

        if self.cut_suffix != 0:
            lemma = word[self.cut_prefix : -self.cut_suffix]
        else:
            lemma = word[self.cut_prefix :]
        lemma += self.append_suffix

        return lemma

    @property
    def cut_length(self) -> int:
        return self.cut_prefix + self.cut_suffix


# from https://github.com/DanAnastasyev/GramEval2020/blob/master/solution/train/lemmatize_helper.py
# changed to work with prereform normalization logic
def predict_lemmatize_rule(
    word: str,
    lemma: str,
    prereform_normalization: PrereformNormalization = PrereformNormalization.NONE,
) -> LemmatizeRule:

    def _predict_lemmatize_rule(word: str, lemma: str, **kwargs: Any) -> LemmatizeRule:

        if len(word) == 0:
            return LemmatizeRule(append_suffix=lemma, **kwargs)

        common_prefix = commonprefix([word, lemma])
        if len(common_prefix) == 0:
            rule = _predict_lemmatize_rule(word[1:], lemma, **kwargs)
            return attrs.evolve(rule, cut_prefix=rule.cut_prefix + 1)

        return LemmatizeRule(
            cut_suffix=len(word) - len(common_prefix),
            append_suffix=lemma[len(common_prefix) :],
            **kwargs,
        )

    normalize_func = FLAG2NORMALIZE.get(prereform_normalization)
    word = word.lower().replace("ё", "е")
    lemma = lemma.lower().replace("ё", "е")

    if normalize_func is None:
        return _predict_lemmatize_rule(word, lemma)

    else:
        rule_casual = _predict_lemmatize_rule(word, lemma)
        rule_norm = _predict_lemmatize_rule(
            normalize_func(word), lemma, prereform_normalization=prereform_normalization
        )

        if rule_casual.cut_length <= rule_norm.cut_length:
            return rule_casual
        else:
            return rule_norm


if __name__ == "__main__":
    for w, l, flag in [
        ("хлѣбъ", "хлеб", PrereformNormalization.NAIVE),
        ("дѣти", "дети", PrereformNormalization.NAIVE),
        ("хлѣбъ", "хлеб", PrereformNormalization.P2M),
        ("и҆ере́й", "иерей", PrereformNormalization.P2M),
        ("кот", "кот", PrereformNormalization.NONE),
    ]:
        rule = predict_lemmatize_rule(w, l, flag)
        pred = rule(w)
        status = "OK " if pred == l else "FAIL"
        print(f"{status:<4} {w!r:<10}->{pred!r:<10} {rule}")
