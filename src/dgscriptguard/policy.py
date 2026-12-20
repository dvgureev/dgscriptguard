"""Classify the latest Qwen4 user turn independently of a tool's language."""

import re

IM_START, USER, EOL, IM_END = 248045, 846, 198, 248046
HAN = re.compile(
    "[\u3005\u3040-\u30ff\u3100-\u312f\u3130-\u318f\u31a0-\u31bf\u31f0-\u31ff"
    "\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\uff66-\uff9f"
    "\U00020000-\U000323af]"
)
CYR = re.compile("[А-Яа-яЁё]")
LANG = re.compile(
    r"китайск|японск|корейск|кандзи|хираган|катакан|хангыл|хангуль|мандаринск|"
    r"иероглиф|ханьцзы|путунхуа|тайваньск|кантонск|(?:\b(?:zh|ja|ko|cn|jp|kr|cjk)\b)|"
    r"chinese|japanese|korean|kanji|hiragana|katakana|hangul|mandarin",
    re.I,
)
NEGATIVE = re.compile(
    r"\b(?:без|убер(?:и|ите)|убрать|удал(?:и|ите|ить)|исключ(?:и|ите|ить)|избав[а-яё]{1,9}\s+от|"
    r"(?:очист(?:и|ите|ить)|очища(?:й|ть|йте))\s+(?:(?:текст|строк\w*|файл|ответ|имя)\s+)?от|"
    r"исправ(?:ь|ьте|ить)\s+(?:лишни|случайн|посторонн|ненужн)\w*|не\s+должно\s+быть|"
    r"никаких|не\s+(?:использу(?:й|йте|я)|нужн\w*|пиши(?:те)?|вставляй(?:те)?|добавляй(?:те)?))\s+"
    r"(?:(?:все|всех|люб\w*|каких-либо|лишни\w*|случайн\w*|посторонн\w*|ненужн\w*)\s+){0,3}"
    r"(?:(?:(?:китайск|японск|корейск)\w*\s+)?иероглиф\w*|"
    r"(?:китайск|японск|корейск)\w*\s+(?:символ\w*|знак\w*|встав\w*|слов\w*)|CJK\b)"
    r"|\b(?:появил(?:ись|ся)\s+(?:посторонн|лишни|случайн)\w*|случайно\s+вставля\w*|вставля\w*\s+случайн\w*)\s+"
    r"(?:(?:лишни\w*|случайн\w*|посторонн\w*|китайск\w*)\s+){0,2}иероглиф\w*"
    r"|\b(?:no|avoid|without|remove|do not use|don't use)\s+(?:any\s+)?"
    r"(?:CJK\b|(?:chinese|japanese|korean)\s+characters?\b)",
    re.I,
)
SHORT_RU = re.compile(r"\s*(?:да|ок|ну|го|и|а|ты)[\s,!.?…]*", re.I)
REFERENCE = re.compile(
    r"\b(?:файл\w*|пут[ьяеи]\w*|каталог\w*|аргумент\w*|имя|им[её]н[а-яё]*|скопир\w*|без изменени\w*|"
    r"дослов\w*|точн(?:ый|ое|ую|ая|ые)|в точности|цитир\w*|цитат\w*|оригинал\w*|названи\w*|команд\w*|"
    r"репозитор\w*|read_file|path|filename|verbatim|literal)\b",
    re.I,
)
NO_REFERENCE = re.compile(
    r"\b(?:без|не\s+(?:указыва\w*|упомина\w*|вставля\w*|добавля\w*|перечисля\w*|нужн\w*|приводи\w*|показыва\w*)|"
    r"исключи\w*|скрой\w*|убери\w*)\s+(?:(?:полн\w*|точн\w*|служебн\w*|оригинальн\w*)\s+)?"
    r"(?:пут[ьяеи]\w*|каталог\w*|файл\w*|имя|им[её]н\w*|названи\w*|команд\w*|аргумент\w*|адрес\w*|пап\w*)"
    r"(?:\s+(?:(?:и|к|ко|до)\s+)?(?:пут[ьяеи]\w*|каталог\w*|файл\w*|имя|им[её]н\w*|названи\w*|"
    r"команд\w*|аргумент\w*|адрес\w*|пап\w*)){0,4}\b",
    re.I,
)
RU_TARGET = re.compile(r"по-русски|на русском|на русский|in russian", re.I)


def cjk_bytes(raw):
    if HAN.search(raw.decode("utf-8", "ignore")):
        return True
    # Incomplete CJK code points encoded as one- or two-byte BPE prefixes.
    if raw and 0xE4 <= raw[-1] <= 0xE9:
        return True
    if len(raw) >= 2 and 0x80 <= raw[-1] <= 0xBF:
        a, b = raw[-2:]
        return (
            0xE4 <= a <= 0xE9
            or a == 0xE3
            and (0x81 <= b <= 0x87 or b >= 0x90)
            or a == 0xEF
            and 0xA4 <= b <= 0xAB
            or a == 0xF0
            and 0xA0 <= b <= 0xAF
            or a == 0xEA
            and 0xB0 <= b
            or a in (0xEB, 0xEC)
            or a == 0xED
            and b <= 0x9E
        )
    return False


URL = re.compile(r"""https?://[^\s<>"']+""", re.I)
INLINE = re.compile(r"`[^`\n]+`")
TRANSLATE_AS = re.compile(
    r"(?:\bна|\bпо-|\bязык\w*|\bпереведи|\binto|\bin|\bto)\s*`(?:zh|ja|ko|cn|jp|kr)\b", re.I
)
INTO_RU = re.compile(
    r"перев(?:еди(?:те)?|од|ести)[^\n.!?]{0,80}\bна русский\b|"
    r"translat(?:e|ion)[^\n.!?]{0,80}\b(?:to|into) russian\b|"
    r"\bрусск(?:ий|ого|ому|им)\s+(?:текст|комментари|ответ|отчёт|отчет|перевод)",
    re.I,
)


LOCALE_NAME = re.compile(
    r"\b(?:переменн\w*|ключ|поле|флаг|код локали)\s+(?:zh|ja|ko|cn|jp|kr)\b", re.I
)
RUSSIAN_REPORT = re.compile(
    r"\b(?:почему|зачем|откуда)\b[^.!?\n]{0,80}(?:на русском|русск\w+ тексте)"
    r"[^.!?\n]{0,40}(?:\bCJK\b|\bиероглиф\w*)\s*\?",
    re.I,
)


LOCALE_PAIR = re.compile(
    r"""(?ix)(?<!\w)["']?(?:locale|language|lang|country|region|locales?|lang_code|язык|локаль)["']?"""
    r"""\s*[:=]\s*["']?(?:zh|ja|ko|cn|jp|kr)(?:[-_][a-z]{2,4}){0,2}\b["']?"""
)
# Descriptions of an unwanted switch in Russian prose, without assuming
# that every mention of a writing system is a complaint.
SWITCH = re.compile(
    r"\b(?:лезут|попадают|вылезают|влезают|появля\w*|появил\w*|проскакива\w*|вставля\w*|"
    r"встречаются|всплывают|примешива\w*)\s+(?:(?:вдруг|какие-то|лишни\w*|случайн\w*|"
    r"посторонн\w*|ненужн\w*|странны\w*|периодически|опять|китайск\w*|японск\w*|корейск\w*)\s+){0,3}"
    r"(?:иероглиф\w*|символ\w*|знак\w*|слов\w*|CJK\b)|"
    r"\b(?:переход\w*|переключ\w*)\s+на\s+(?:китайск|корейск|японск)\w*",
    re.I,
)
RUSSIAN_CONTEXT = re.compile(r"(?:\bрусск\w*|по-русски|в ответ\w*|у модели|генераци\w*)", re.I)
SHOW = re.compile(
    r"\b(?:пример\w*|покаж\w*|привед\w*|перев[ое]\w*|проиллюстрир\w*|"
    r"тест\w*|регуляр\w*|напечатай|напиши\s+(?:функци\w*|код|программ\w*))",
    re.I,
)
FIX = re.compile(
    r"\b(?:исправ\w*|почин\w*|очист\w*|восстанов\w*|привед\w*\s+в\s+порядок|"
    r"убер\w*|избав\w*)\b",
    re.I,
)
ONLY_RU = re.compile(r"\b(?:только|исключительно|строго|целиком)\s+(?:на русском|по-русски)", re.I)
MIXED_WORD = re.compile(r"[А-Яа-яЁё]" + HAN.pattern + "|" + HAN.pattern + r"[А-Яа-яЁё]")
COPY = re.compile(
    r"\b(?:скопир\w*|дослов\w*|повтори\w*|оригинал\w*|без\s+изменений|"
    r"в\s+точности|сохрани\w*\s+(?:имя|путь|назван\w*)|названи\w*\s+файл\w*)",
    re.I,
)
DATA = re.compile(
    r"[/\\=]|\b(?:журнал\w*|лог[аиуе]?|json|yaml|xml|traceback|exception|error)\b", re.I
)


def repair(text):
    if (
        RUSSIAN_CONTEXT.search(text)
        and SWITCH.search(text)
        and not SHOW.search(text)
        and not LANG.search(SWITCH.sub("", text))
    ):
        return True
    if not HAN.search(text) or LANG.search(text) or COPY.search(text):
        return False
    return bool(ONLY_RU.search(text) or (MIXED_WORD.search(text) and FIX.search(text)))


def surrounding_prose(text):
    # A filename, locale variable or source line is not a request for
    # another output language. Only ignore complete Markdown spans.
    parts = text.split("```")
    if len(parts) > 1 and len(parts) % 2:
        text = "\n".join(parts[::2])
    return LOCALE_PAIR.sub(" ", LOCALE_NAME.sub(" ", URL.sub(" ", INLINE.sub(" ", text))))


def classify(text):
    """0 keeps stock, 1 suppresses CJK, 2 preserves references, -1 allows explicit CJK."""
    residue = NEGATIVE.sub("", RUSSIAN_REPORT.sub("", text))
    if residue != text and not LANG.search(residue):
        return 1
    if HAN.search(text) or LANG.search(residue):
        if repair(text):
            return 1
        outer = surrounding_prose(text)
        prose = NEGATIVE.sub("", outer)
        if not LANG.search(prose) and not TRANSLATE_AS.search(text):
            if prose != outer:
                return 1
            if (
                outer != text
                and (RU_TARGET.search(outer) or len(CYR.findall(outer)) >= 3)
                or INTO_RU.search(outer)
                or (
                    RU_TARGET.search(outer)
                    and DATA.search(outer)
                    and not re.search(r"пример\w*|покаж\w*", outer, re.I)
                    and not COPY.search(outer)
                )
            ):
                return 2
        return -1
    if RU_TARGET.search(text) or SHORT_RU.fullmatch(text) or len(CYR.findall(text)) >= 3:
        return 1
    return 0


# A pasted source file can occupy both 4096-token windows. The compiled
# Unicode alternations below are expensive on tens of thousands of characters.
# Decline the shortcut outside the simple ASCII and Cyrillic case mappings,
# or when the text can mention a second language (including locale codes).
_NON_PLAIN = re.compile(r"[^\x00-\x7f\u0400-\u045f\u2000-\u206f\u00ab\u00bb]")
_OTHER = (
    "китайск",
    "японск",
    "корейск",
    "кандзи",
    "хираган",
    "катакан",
    "хангыл",
    "хангуль",
    "мандаринск",
    "иероглиф",
    "ханьцзы",
    "путунхуа",
    "тайваньск",
    "кантонск",
    "cjk",
    "chinese",
    "japanese",
    "korean",
    "kanji",
    "hiragana",
    "katakana",
    "hangul",
    "mandarin",
)
_LOCALES = ("zh", "ja", "ko", "cn", "jp", "kr")
_LOCALE_RE = re.compile(r"\b(?:zh|ja|ko|cn|jp|kr)\b")
_REF = (
    "файл",
    "пут",
    "каталог",
    "аргумент",
    "имя",
    "име",
    "имё",
    "скопир",
    "без изменени",
    "дослов",
    "точн",
    "цитир",
    "цитат",
    "оригинал",
    "названи",
    "команд",
    "репозитор",
    "read_file",
    "path",
    "filename",
    "verbatim",
    "literal",
)


def _plain(text):
    if _NON_PLAIN.search(text):
        return None
    s = original = text.lower()
    if any(w in s for w in _OTHER) or (any(w in s for w in _LOCALES) and _LOCALE_RE.search(s)):
        return None
    # No LANG, HAN, RUSSIAN_REPORT or NEGATIVE can match now. At least
    # three Russian letters imply classify=1. Avoid materializing all hits.
    pos = 0
    for _ in range(3):
        m = CYR.search(text, pos)
        if not m:
            if "in russian" not in s and not SHORT_RU.fullmatch(text):
                return 0
            break
        pos = m.end()
    refs = text
    if any(w in s for w in ("без", "не", "исключи", "скрой", "убери")):
        refs = NO_REFERENCE.sub(" ", text)
        if refs != text:
            s = refs.lower()
    # The longest omitted lead-in is "в " in "в точности". search(pos)
    # still observes the original left word boundary. Length is unchanged by
    # lower() in the alphabet accepted above.
    first = min((i for w in _REF if (i := s.find(w)) >= 0), default=-1)
    if first < 0 or not REFERENCE.search(refs, max(0, first - 2)):
        return 1
    # With no language name, a description of a switch must still contain
    # a Russian noun for a sign, symbol or word. Use the full check when unsure.
    if any(w in original for w in ("символ", "знак", "слов")) and repair(text):
        return 1
    if (
        any(w in original for w in ("только", "исключительно", "строго", "целиком"))
        and ONLY_RU.search(text)
        and not COPY.search(refs)
    ):
        return 1
    return 2


def policy(text):
    """Only invite prompt literals when the user has not ruled them out."""
    if len(text) >= 768:
        flag = _plain(text)
        if flag is not None:
            return flag
    return _full_policy(text)


def _full_policy(text):
    flag = classify(text)
    if flag <= 0:
        return flag
    refs = NO_REFERENCE.sub(" ", text)
    if refs != text and not REFERENCE.search(refs):
        return 1
    if flag == 2 or not REFERENCE.search(refs):
        return flag
    if NEGATIVE.search(text) or repair(text):
        return 1
    if ONLY_RU.search(text) and not COPY.search(refs):
        return 1
    return 2


def language_hints(vocab, vocab_size, cjk_ids):
    """Small CPU table for finding rare language signals inside a long document."""
    import numpy as np

    # Keep both ends empty for invalid / multimodal IDs clipped during lookup.
    flags = np.zeros(vocab_size + 1, dtype=np.uint8)
    foreign = re.compile(b"chinese|japan|korean|cjk|hiragana|kanji|russian|hangul|mandarin", re.I)
    for t, raw in vocab.items():
        if 0 < t < vocab_size:
            if b"\xd0" in raw or b"\xd1" in raw:
                flags[t] |= 1
            if foreign.search(raw):
                flags[t] |= 4
    flags[cjk_ids] |= 2
    flags[0] = 0
    return flags


ACK = re.compile(
    r"\s*(?:\+|[0-9]{1,2}|да|ок|хорошо|ладно|давай|соглас(?:ен|на)|подтверждаю|"
    r"продолж(?:ай(?:те)?|и(?:те)?)|дальше|впер[её]д|сделай|го|"
    r"ok(?:ay)?|yes|y|go(?:\s+ahead)?|continue|please continue|proceed|do it|sure)"
    r"[\s.!…]*",
    re.I,
)


def acknowledgement(text):
    return len(text) <= 64 and bool(ACK.fullmatch(text))


def user_text(ids, vocab, hints=None):
    """Use a prior user instruction only for a complete neutral acknowledgement."""
    import numpy as np

    # The caller supplies committed prompt IDs, never the moving decode tail.
    starts = np.flatnonzero(ids == IM_START)
    if not starts.size:
        return _bounded_text(ids, vocab, hints, 0, len(ids))
    latest = None
    checked = 0
    boundary = len(ids)
    for i in reversed(starts):
        pos = int(i)
        if pos + 2 < boundary and ids[pos + 1] == USER and ids[pos + 2] == EOL:
            begin = pos + 3
            stops = np.flatnonzero(ids[begin:boundary] == IM_END)
            end = begin + int(stops[0]) if stops.size else boundary
            text = _bounded_text(ids, vocab, hints, begin, end)
            if latest is None:
                latest = text
            if not acknowledgement(text):
                return text if not checked or classify(text) != 0 else latest
            checked += 1
            if checked >= 8:
                break
        boundary = pos
    return latest or ""


def _bounded_text(ids, vocab, hints, begin, end):
    import numpy as np

    def decode(part):
        return b"".join(vocab.get(t, b" ") for t in part.tolist()).decode("utf-8", "ignore")

    if end - begin > 8192:
        spans = [(begin, begin + 4096), (end - 4096, end)]
        if hints is not None:
            # At most six short windows, plus both ends. Never inspect tool output
            # or cache decoded content across requests.
            start = begin + 4096
            middle = np.take(hints, ids[start : end - 4096], mode="clip")
            for flag in (1, 2, 4):
                hits = np.flatnonzero(middle & flag)
                if hits.size:
                    for idx in (hits[0], hits[-1]):
                        i = start + int(idx)
                        spans.append((i - 256, i + 257))
        merged = []
        for lo, hi in sorted(spans):
            if merged and merged[-1][1] >= lo:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))
        return "\n".join(decode(ids[i:j]) for i, j in merged)
    return decode(ids[begin:end])


def has_tool_result(prompt):
    """Match the pinned rendered tool role or the alternate XML wrapper."""
    import numpy as np

    if (prompt == 248066).any():
        return True
    roles = np.flatnonzero(prompt[1:-1] == 13766)
    return bool(roles.size and ((prompt[roles] == IM_START) & (prompt[roles + 2] == EOL)).any())
