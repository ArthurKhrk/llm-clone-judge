"""Лексический анализ и нормализация идентификаторов.

Схожесть пар в статье Zhu et al. (2025) считается как коэффициент Левенштейна
по последовательностям токенов, в которых идентификаторы нормализованы.
Здесь реализован простой многоязычный токенизатор (Java, C, C++, Python):
комментарии удаляются, идентификаторы (кроме ключевых слов) заменяются на ID,
литералы — на LIT (опционально).
"""
from __future__ import annotations

import re
from typing import List

KEYWORDS = {
    "java": {
        "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
        "class", "const", "continue", "default", "do", "double", "else", "enum",
        "extends", "final", "finally", "float", "for", "goto", "if", "implements",
        "import", "instanceof", "int", "interface", "long", "native", "new",
        "package", "private", "protected", "public", "return", "short", "static",
        "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
        "transient", "try", "void", "volatile", "while", "true", "false", "null",
        "var", "record",
    },
    "c": {
        "auto", "break", "case", "char", "const", "continue", "default", "do",
        "double", "else", "enum", "extern", "float", "for", "goto", "if", "inline",
        "int", "long", "register", "restrict", "return", "short", "signed",
        "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned",
        "void", "volatile", "while", "bool", "true", "false", "NULL",
    },
    "python": {
        "False", "None", "True", "and", "as", "assert", "async", "await", "break",
        "class", "continue", "def", "del", "elif", "else", "except", "finally",
        "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
        "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    },
}
KEYWORDS["cpp"] = KEYWORDS["c"] | {
    "alignas", "alignof", "catch", "class", "constexpr", "decltype", "delete",
    "explicit", "export", "friend", "mutable", "namespace", "new", "noexcept",
    "nullptr", "operator", "private", "protected", "public", "static_assert",
    "template", "this", "throw", "try", "typeid", "typename", "using", "virtual",
}
LANG_ALIASES = {"c++": "cpp", "cxx": "cpp", "py": "python", "c": "c", "java": "java"}

_COMMENT_C = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
_COMMENT_PY = re.compile(r"#[^\n]*")
_PREPROC = re.compile(r"^\s*#\s*(include|define|pragma|ifn?def|endif|if|else|undef)\b[^\n]*", re.M)

_TOKEN = re.compile(
    r"""
    (?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
  | (?P<num>\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[lLfFdDuU]*\b|\b0[xX][0-9a-fA-F]+\b)
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>>>>=|<<=|>>=|\*\*=|//=|->|::|\+\+|--|&&|\|\||==|!=|<=|>=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|\*\*|//|[{}()\[\];,.<>+\-*/%=!&|^~?:@])
    """,
    re.X,
)


def canon_lang(language: str) -> str:
    lang = (language or "java").lower()
    return LANG_ALIASES.get(lang, lang)


def strip_comments(code: str, language: str = "java") -> str:
    lang = canon_lang(language)
    if lang == "python":
        # docstring-строки оставляем как литералы, удаляем только '#'-комментарии
        return _COMMENT_PY.sub("", code)
    code = _COMMENT_C.sub(" ", code)
    if lang in ("c", "cpp"):
        code = _PREPROC.sub(" ", code)
    return code


def tokenize(code: str, language: str = "java") -> List[str]:
    """Возвращает список исходных токенов без комментариев и пробелов."""
    return [m.group(0) for m in _TOKEN.finditer(strip_comments(code, language))]


def normalize_tokens(code: str, language: str = "java", normalize_literals: bool = False) -> List[str]:
    """Токены с нормализованными идентификаторами (ID) и, опционально, литералами (LIT)."""
    lang = canon_lang(language)
    kw = KEYWORDS.get(lang, KEYWORDS["java"])
    out: List[str] = []
    for m in _TOKEN.finditer(strip_comments(code, lang)):
        kind, text = m.lastgroup, m.group(0)
        if kind == "id":
            out.append(text if text in kw else "ID")
        elif kind in ("str", "num"):
            out.append("LIT" if normalize_literals else text)
        else:
            out.append(text)
    return out
