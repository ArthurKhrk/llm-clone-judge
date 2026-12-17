"""Многокритериальный выбор конфигурации LLM-судьи (дисциплина «Методы принятия решений»).

Альтернатива — конфигурация судьи (модель, промпт, схема), критерии — F1 на CN-random,
F1 на BCB-random, доля пар, отправляемых в LLM, и согласованность cons@5.
Модуль строит множество Парето, для каждой доминируемой альтернативы указывает,
какие альтернативы её доминируют (поле linkedTo, как в форматах курса), и выбирает
итоговую альтернативу: ограничения «критерий >= порог», затем лексикографический порядок.

Вход: XML в формате DecisionModel (Criteria/Criterion с атрибутом goal, Alternatives/Alternative)
или JSON {"criteria": [{"name", "goal"}], "alternatives": [{"name", "scores": {...}}]}.
Выход: JSON с вариантами, флагом nodominated и выбранной альтернативой.
"""
# ^ Описание модуля: варианты, критерии, Парето, ограничения, выбор.

# Модуль для чтения и записи JSON.
import json
# Модуль для чтения XML; сокращаем имя до ET.
import xml.etree.ElementTree as ET
# Подсказки типов.
from typing import Dict, List, Optional, Sequence, Tuple

Criterion = Dict[str, str]          # {"name": ..., "goal": "maximize" | "minimize"}
Alternative = Dict[str, object]     # {"name": ..., "scores": {criterion: value}}


# Читает модель выбора (критерии и варианты) из файла.
def load_model(path: str) -> Tuple[List[Criterion], List[Alternative]]:
    """Читает модель выбора из XML (DecisionModel) или JSON."""
    # Если файл JSON...
    if path.lower().endswith(".json"):
        # ...открываем его; utf-8-sig понимает и файлы со скрытой меткой BOM от Блокнота.
        with open(path, encoding="utf-8-sig") as f:
            # Превращаем текст JSON в словарь Python.
            d = json.load(f)
        # Критерии: имя и цель (если цель не указана — «максимизировать»).
        crit = [{"name": c["name"], "goal": c.get("goal", "maximize")} for c in d["criteria"]]
        # Варианты: имя и оценки, все оценки приводим к дробным числам.
        alts = [{"name": a["name"], "scores": {k: float(v) for k, v in a["scores"].items()}}
                for a in d["alternatives"]]
        # Возвращаем критерии и варианты.
        return crit, alts
    # Иначе файл XML: читаем и берём корневой элемент.
    root = ET.parse(path).getroot()
    # Критерии из тегов <Criterion name="..." goal="...">.
    crit = [{"name": c.get("name"), "goal": c.get("goal", "maximize")}
            for c in root.find("Criteria").findall("Criterion")]
    # Список вариантов будем заполнять в цикле.
    alts = []
    # Перебираем теги <Alternative>.
    for a in root.find("Alternatives").findall("Alternative"):
        # Для каждого критерия берём одноимённый вложенный тег и его текст как число.
        scores = {c["name"]: float(a.find(c["name"]).text) for c in crit}
        # Имя варианта — из атрибута name, а если его нет — из id.
        alts.append({"name": a.get("name") or a.get("id"), "scores": scores})
    # Возвращаем критерии и варианты.
    return crit, alts


# Проверяет, доминирует ли вариант a вариант b.
def dominates(a: Dict[str, float], b: Dict[str, float], crit: Sequence[Criterion]) -> bool:
    """a доминирует b: не хуже по всем критериям и строго лучше хотя бы по одному."""
    # Пока не нашли критерия, где a строго лучше.
    better = False
    # Перебираем все критерии.
    for c in crit:
        # Оценки a и b по этому критерию.
        x, y = a[c["name"]], b[c["name"]]
        # Если критерий «чем меньше, тем лучше»...
        if c["goal"] == "minimize":
            # ...меняем знак: теперь везде «больше — лучше», и сравнение одно.
            x, y = -x, -y
        # Если a хуже хотя бы по одному критерию...
        if x < y:
            # ...доминирования точно нет.
            return False
        # Если a строго лучше...
        if x > y:
            # ...запоминаем это.
            better = True
    # Доминирует, только если нигде не хуже И хотя бы где-то лучше.
    return better


# Для каждого варианта: входит ли он в множество Парето и кто его доминирует.
def pareto(crit: Sequence[Criterion], alts: Sequence[Alternative]) -> List[dict]:
    """Для каждой альтернативы — флаг недоминируемости и список доминирующих альтернатив."""
    # Результат.
    out = []
    # Перебираем каждый вариант a.
    for a in alts:
        # Имена всех других вариантов b, которые доминируют a.
        dom_by = [b["name"] for b in alts if b is not a and dominates(b["scores"], a["scores"], crit)]
        # Записываем: имя, недоминируемый ли (никто не доминирует), оценки по порядку критериев, кто доминирует.
        out.append({"name": a["name"], "nodominated": not dom_by,
                    "scores": [a["scores"][c["name"]] for c in crit], "linkedTo": dom_by})
    # Возвращаем список.
    return out


# Выбирает один вариант: Парето -> ограничения -> порядок важности критериев.
def choose(crit: Sequence[Criterion], alts: Sequence[Alternative],
           constraints: Optional[Dict[str, float]] = None,
           order: Optional[Sequence[str]] = None) -> Optional[str]:
    """Выбор на множестве Парето: ограничения вида «критерий не хуже порога»,
    затем лексикографическое сравнение по критериям в порядке order."""
    # Словарь «критерий -> цель», чтобы быстро узнавать, максимизировать или минимизировать.
    goals = {c["name"]: c["goal"] for c in crit}
    # Шаг 1: оставляем только недоминируемые варианты.
    front = [a for a, p in zip(alts, pareto(crit, alts)) if p["nodominated"]]
    # Шаг 2: перебираем ограничения (если их не передали — пустой словарь).
    for name, bound in (constraints or {}).items():
        # Для «больше — лучше» нужно значение >= порога, для «меньше — лучше» — <= порога.
        front = [a for a in front if (a["scores"][name] >= bound if goals[name] == "maximize"
                                      else a["scores"][name] <= bound)]
    # Если ограничения отсеяли всех...
    if not front:
        # ...выбора нет.
        return None
    # Шаг 3: порядок важности критериев; если не задан — порядок, в котором критерии описаны.
    order = list(order or [c["name"] for c in crit])
    # Ключ сравнения: кортеж оценок по порядку важности (для «меньше — лучше» со знаком минус).
    key = lambda a: tuple(a["scores"][n] if goals[n] == "maximize" else -a["scores"][n] for n in order)
    # Кортежи сравниваются по первому элементу, при равенстве — по второму и т. д.; берём наибольший.
    return max(front, key=key)["name"]


# Точка входа для команды «pareto» из командной строки.
def pareto_main(args) -> int:
    # Читаем модель выбора из файла, указанного в --input.
    crit, alts = load_model(args.input)
    # Ограничения будем собирать в словарь.
    constraints = {}
    # Каждое ограничение пришло строкой вида "cons5>=0.9" (или "llm_share<=0.5").
    for item in args.constraint or []:
        # Делим строку по знаку на имя и значение.
        name, value = item.split(">=") if ">=" in item else item.split("<=")
        # Убираем пробелы у имени, значение превращаем в число.
        constraints[name.strip()] = float(value)
    # Порядок критериев пришёл строкой "a,b,c" — делим по запятым (если не задан — None).
    order = [s.strip() for s in args.order.split(",")] if args.order else None
    # Строим множество Парето.
    variants = pareto(crit, alts)
    # Выбираем лучший вариант.
    best = choose(crit, alts, constraints, order)
    # Собираем всё в один словарь для записи в файл.
    result = {"criteria": crit, "variants": variants,
              "pareto": [v["name"] for v in variants if v["nodominated"]],
              "constraints": constraints, "order": order or [c["name"] for c in crit], "choice": best}
    # Открываем файл результата для записи.
    with open(args.out, "w", encoding="utf-8") as f:
        # Пишем JSON; ensure_ascii=False — чтобы русские буквы остались читаемыми; indent=2 — отступы.
        json.dump(result, f, ensure_ascii=False, indent=2)
    # Печатаем сколько всего вариантов и сколько недоминируемых.
    print(f"Альтернатив: {len(alts)}; недоминируемых: {len(result['pareto'])}")
    # Перебираем варианты...
    for v in variants:
        # ...и для недоминируемых...
        if v["nodominated"]:
            # ...печатаем имя и оценки.
            print("  ", v["name"], v["scores"])
    # Печатаем выбор и куда записан результат.
    print(f"Выбор с ограничениями {constraints}: {best} -> {args.out}")
    # Если передан эталонный файл (--check)...
    if args.check:
        # ...открываем его...
        with open(args.check, encoding="utf-8") as f:
            # ...и читаем.
            ref = json.load(f)
        # Совпадают ли множество Парето и выбор с эталоном.
        ok = ref["pareto"] == result["pareto"] and ref["choice"] == result["choice"]
        # Сообщаем результат проверки.
        print("ПРОВЕРКА ПРОЙДЕНА" if ok else "ПРОВЕРКА НЕ ПРОЙДЕНА")
        # Код возврата: 0 — успех, 1 — расхождение.
        return 0 if ok else 1
    # Проверки не было — просто успех.
    return 0
