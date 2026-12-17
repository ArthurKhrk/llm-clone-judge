"""Лексический анализ и нормализация идентификаторов.

Схожесть пар в статье Zhu et al. (2025) считается как коэффициент Левенштейна
по последовательностям токенов, в которых идентификаторы нормализованы.
Здесь реализован простой многоязычный токенизатор (Java, C, C++, Python):
комментарии удаляются, идентификаторы (кроме ключевых слов) заменяются на ID,
литералы — на LIT (опционально).
"""
# ^ Строка документации модуля: короткое описание, что делает файл. На работу программы не влияет.

# Разрешает писать подсказки типов вроде List[str] в любой версии Python 3.7+ без ошибок.
from __future__ import annotations

# Модуль регулярных выражений: с его помощью мы «вырезаем» из текста комментарии и слова.
import re
# List — подсказка типа «список». Нужна только для читаемости, на работу не влияет.
from typing import List

# Словарь ключевых слов по языкам. Ключевые слова НЕ заменяются на ID,
# потому что они задают структуру программы (for, if, return ...).
KEYWORDS = {
    # Ключевые слова Java. Множество {...} — быстрая проверка «есть ли слово в наборе».
    "java": {
        "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
        "class", "const", "continue", "default", "do", "double", "else", "enum",
        "extends", "final", "finally", "float", "for", "goto", "if", "implements",
        "import", "instanceof", "int", "interface", "long", "native", "new",
        "package", "private", "protected", "public", "return", "short", "static",
        "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
        "transient", "try", "void", "volatile", "while", "true", "false", "null",
        "var", "record",
    },  # конец набора Java
    # Ключевые слова языка C.
    "c": {
        "auto", "break", "case", "char", "const", "continue", "default", "do",
        "double", "else", "enum", "extern", "float", "for", "goto", "if", "inline",
        "int", "long", "register", "restrict", "return", "short", "signed",
        "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned",
        "void", "volatile", "while", "bool", "true", "false", "NULL",
    },  # конец набора C
    # Ключевые слова Python. Встроенные функции (sum, len, print) сюда НЕ входят,
    # поэтому они станут ID — это сознательное упрощение, как у авторов статьи.
    "python": {
        "False", "None", "True", "and", "as", "assert", "async", "await", "break",
        "class", "continue", "def", "del", "elif", "else", "except", "finally",
        "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
        "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
    },  # конец набора Python
}  # конец словаря KEYWORDS
# C++ = все слова C (оператор | объединяет множества) плюс слова, которые есть только в C++.
KEYWORDS["cpp"] = KEYWORDS["c"] | {
    "alignas", "alignof", "catch", "class", "constexpr", "decltype", "delete",
    "explicit", "export", "friend", "mutable", "namespace", "new", "noexcept",
    "nullptr", "operator", "private", "protected", "public", "static_assert",
    "template", "this", "throw", "try", "typeid", "typename", "using", "virtual",
}  # конец набора C++
# Другие написания названий языков -> одно «каноническое» имя (например, "py" -> "python").
LANG_ALIASES = {"c++": "cpp", "cxx": "cpp", "py": "python", "c": "c", "java": "java"}

# Шаблон комментариев C/C++/Java: «// до конца строки» ИЛИ «/* ... */».
# Флаг re.S разрешает точке «.» захватывать переводы строк, чтобы /* */ мог быть многострочным.
_COMMENT_C = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
# Шаблон комментария Python: «# и всё до конца строки».
_COMMENT_PY = re.compile(r"#[^\n]*")
# Шаблон директив препроцессора C/C++ (#include, #define, ...). Флаг re.M: «^» = начало каждой строки.
_PREPROC = re.compile(r"^\s*#\s*(include|define|pragma|ifn?def|endif|if|else|undef)\b[^\n]*", re.M)

# Главный шаблон: делит код на токены («слова» программы). Внутри четыре именованные группы,
# проверяются по порядку, побеждает первая подошедшая:
#   str — строка в двойных или одинарных кавычках; \\. разрешает экранирование вроде \" внутри;
#   num — число: целое, дробное, с экспонентой (1e-5), с суффиксом (10L, 2.0f) или шестнадцатеричное (0xFF);
#   id  — имя: начинается с буквы или «_», дальше буквы, цифры, «_» (сюда же попадают ключевые слова);
#   op  — оператор или знак. Длинные операторы стоят ПЕРВЫМИ (>>>=, +=, ==), иначе «+=» разрезалось бы на «+» и «=».
# Флаг re.X разрешает писать шаблон в несколько строк с пробелами — пробелы внутри игнорируются.
# Пробелы и переводы строк в код ни в одну группу не попадают, поэтому просто пропускаются.
_TOKEN = re.compile(
    r"""
    (?P<str>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')
  | (?P<num>\b\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[lLfFdDuU]*\b|\b0[xX][0-9a-fA-F]+\b)
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op>>>>=|<<=|>>=|\*\*=|//=|->|::|\+\+|--|&&|\|\||==|!=|<=|>=|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|\*\*|//|[{}()\[\];,.<>+\-*/%=!&|^~?:@])
    """,
    re.X,
)  # конец шаблона _TOKEN


# Приводит название языка к одному виду: "Python", "py", "PY" -> "python".
def canon_lang(language: str) -> str:
    # Если язык не передан (None или пустая строка), берём "java"; .lower() делает буквы строчными.
    lang = (language or "java").lower()
    # Ищем синоним в словаре; если его там нет — возвращаем название как есть.
    return LANG_ALIASES.get(lang, lang)


# Удаляет из кода комментарии (и директивы препроцессора для C/C++).
def strip_comments(code: str, language: str = "java") -> str:
    # Сначала приводим название языка к каноническому виду.
    lang = canon_lang(language)
    # Для Python свои правила комментариев.
    if lang == "python":
        # docstring-строки оставляем как литералы, удаляем только '#'-комментарии
        # .sub("", code) заменяет каждый найденный комментарий на пустую строку.
        return _COMMENT_PY.sub("", code)
    # Для C-подобных языков заменяем комментарий пробелом, чтобы не «склеить» соседние слова.
    code = _COMMENT_C.sub(" ", code)
    # Только для C и C++ дополнительно убираем строки #include, #define и т. п.
    if lang in ("c", "cpp"):
        # Каждая такая директива тоже заменяется пробелом.
        code = _PREPROC.sub(" ", code)
    # Возвращаем код без комментариев.
    return code


# Делит код на токены БЕЗ замены имён (нужно для отладки и тестов).
def tokenize(code: str, language: str = "java") -> List[str]:
    """Возвращает список исходных токенов без комментариев и пробелов."""
    # finditer находит по очереди все токены; m.group(0) — текст найденного токена.
    return [m.group(0) for m in _TOKEN.finditer(strip_comments(code, language))]


# Главная функция модуля: код -> список нормализованных токенов.
def normalize_tokens(code: str, language: str = "java", normalize_literals: bool = False) -> List[str]:
    """Токены с нормализованными идентификаторами (ID) и, опционально, литералами (LIT)."""
    # Каноническое название языка ("py" -> "python").
    lang = canon_lang(language)
    # Набор ключевых слов этого языка; для незнакомого языка берём набор Java.
    kw = KEYWORDS.get(lang, KEYWORDS["java"])
    # Сюда будем складывать результат.
    out: List[str] = []
    # Перебираем все токены кода, из которого уже удалены комментарии.
    for m in _TOKEN.finditer(strip_comments(code, lang)):
        # kind — какая группа сработала (str/num/id/op), text — сам токен.
        kind, text = m.lastgroup, m.group(0)
        # Если токен — имя...
        if kind == "id":
            # ...ключевое слово оставляем как есть, любое другое имя заменяем на "ID".
            out.append(text if text in kw else "ID")
        # Если токен — строка или число...
        elif kind in ("str", "num"):
            # ...при включённом флаге заменяем на "LIT", иначе оставляем (по умолчанию 0 и 1 различаются).
            out.append("LIT" if normalize_literals else text)
        # Всё остальное — операторы и знаки препинания.
        else:
            # Их оставляем без изменений: они важны для структуры кода.
            out.append(text)
    # Возвращаем готовый список, например ['def', 'ID', '(', 'ID', ')', ':', ...].
    return out
