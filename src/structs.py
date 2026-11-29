import attr
import pandas as pd

# from https://github.com/DanAnastasyev/GramEval2020/blob/master/solution/train/lemmatize_helper.py
@attr.s(frozen=True)
class LemmatizeRule(object):
    cut_prefix = attr.ib(default=0)
    cut_suffix = attr.ib(default=0)
    append_suffix = attr.ib(default='')
    lower = attr.ib(default=False)
    capitalize = attr.ib(default=False)
    upper = attr.ib(default=False)

    def to_dict(self):
        return attr.asdict(self)

    def __call__(self, word: str):

        if self.lower:
            word = word.lower()
        if self.capitalize:
            word = word.capitalize()
        if self.upper:
            word = word.upper()

        if self.cut_suffix != 0:
            lemma = word[self.cut_prefix: -self.cut_suffix]
        else:
            lemma = word[self.cut_prefix:]
        lemma += self.append_suffix

        return lemma
