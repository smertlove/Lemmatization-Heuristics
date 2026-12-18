from functools import wraps
from prereform2modern import Processor  # type: ignore[import-untyped]
from typing import Callable, TypeVar, Any, cast

R = TypeVar("R")
T = TypeVar("T", bound="NaivePrereformNormalizer")


def _as_is_if_not_russian(
    func: Callable[[T, str], R],
) -> Callable[[T, str], R]:
    @wraps(func)
    def wrapper(self: T, token: str) -> R:
        if not (set(token) - self._latin_i_variants) & self._ru_lets_ext:
            return token  # type: ignore[return-value]
        return func(self, token)

    return wrapper


class NaivePrereformNormalizer:
    _prereform_remap_dict = {
        "Ѣ": "Е",
        "ѣ": "е",  # ять -- добавлено
        "Ѳ": "Ф",
        "ѳ": "ф",
        "Ѵ": "И",
        "ѵ": "и",
        "Ï": "И",
        "ï": "и",
        "ı": "и",
        "І": "И",
        "і": "и",  # І --> И (в оригинале и -- строчная)
        "ӥ": "й",
        "Ѡ": "О",
        "ѡ": "о",
        "Ѥ": "Е",
        "ѥ": "е",
        "Ѧ": "Я",
        "ѧ": "я",
        "Ѩ": "Я",
        "ѩ": "я",
        "Ѫ": "У",
        "ѫ": "у",
        "ѭ": "ю",
        "Ѯ": "Кс",
        "ѯ": "кс",
        "Ѱ": "Пс",
        "ѱ": "пс",
        "Ѹ": "У",
        "ѹ": "у",
        "Ѽ": "О",
        "ѽ": "о",
        "Ѿ": "О",
        "ѿ": "о",
    }

    _ru_lets_ext = set(
        "АаБбВвГгДдЕеЁёЖжЗзИиЙйКкЛлМмНнОоПпРрСсТтУуФфХхЦцЧчШшЩщЪъЫыЬьЭэЮюЯя"
    ) | set(_prereform_remap_dict)
    _latin_i_variants = set(
        "iı"
    )  # эти буквы есть в ремапе, но по ним не делаем вывод, что токен русский

    @_as_is_if_not_russian
    def normalize(self, token: str) -> str:
        return "".join([self._prereform_remap_dict.get(c, c) for c in token])  # ремэпим


class Prereform2ModernNormalizer(NaivePrereformNormalizer):

    @_as_is_if_not_russian
    def normalize(self, token: str) -> str:
        text_res, _, _ = Processor.process_text(
            text=token, show=False, delimiters=False, check_brackets=False
        )

        text_res = cast(str, text_res)

        return text_res
