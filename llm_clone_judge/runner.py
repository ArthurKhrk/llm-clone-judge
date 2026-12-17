"""Экспериментальный конвейер: прогоны RQ1, RQ2 и оценка двухэтапной схемы.

Все ответы моделей журналируются в JSONL (results/<run>/responses.jsonl), поэтому
прерванный прогон можно продолжить, а двухэтапная схема оценивается по уже
полученным ответам без повторных платных вызовов.
"""
# ^ Описание модуля простыми словами: здесь «движок» экспериментов из статьи.
#   RQ1 (вопрос исследования 1) — насколько точно модель находит клоны;
#   RQ2 (вопрос 2) — насколько стабильно модель отвечает, если спросить её одно и то же несколько раз.
#   Каждый ответ модели сразу дописывается строкой в файл-журнал responses.jsonl (JSONL = «один JSON на строку»).
#   Плюсы: если прогон оборвался, при перезапуске уже полученные ответы берутся из журнала, а не запрашиваются снова;
#   а двухэтапную схему можно оценить по журналу, не тратя деньги/время на новые запросы к модели.

# Разрешает подсказки типов в старых версиях Python.
from __future__ import annotations

# csv — запись таблиц результатов в файлы .csv (их открывают в Excel).
import csv
# json — чтение и запись строк журнала.
import json
# time — замер времени ответа модели.
import time
# defaultdict — словарь, который сам создаёт значение по умолчанию для нового ключа. (В этом файле не используется.)
from collections import defaultdict
# Path — работа с путями к файлам и папкам.
from pathlib import Path
# Подсказки типов: словарь, «что угодно, по чему можно пройти циклом», список, «значение или None», последовательность.
from typing import Dict, Iterable, List, Optional, Sequence

# Общий интерфейс клиента модели (Ollama, OpenAI, заглушка).
from .connectors import LLMClient
# Одна пара фрагментов кода с меткой и метаданными.
from .datasets import CodePair
# Дискриминатор: из текста ответа модели достаёт True («да, клон») / False («нет») / None (непонятно).
from .discriminator import parse_verdict
# Метрики: матрица ошибок, кривая согласованности, разброс F1 по повторам, метрики по диапазонам схожести.
from .metrics import confusion, consistency_curve, f1_range_over_repeats, scores_by_bin
# Сборка текста промпта P0–P3 для пары.
from .prompts import build_prompt
# lexical_only — оценка «только счётчик схожести»; simulate_offline — оценка двухэтапной схемы по готовым ответам.
from .two_stage import lexical_only, simulate_offline


# Журнал ответов модели: хранит их в файле и в памяти, чтобы не спрашивать модель повторно об одном и том же.
class ResponseLog:
    # Конструктор: путь к файлу журнала.
    def __init__(self, path: Path):
        # Запоминаем путь (Path(...) — на случай, если передали обычную строку).
        self.path = Path(path)
        # Создаём папку для журнала, если её нет.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Словарь «ключ запроса -> запись». Ключ — кортеж (модель, промпт, температура, набор, пара, номер повтора).
        self.done: Dict[tuple, dict] = {}
        # Если журнал уже существует (прогон продолжается после обрыва) —
        if self.path.exists():
            # читаем его построчно
            for line in self.path.open(encoding="utf-8"):
                # и пропускаем пустые строки.
                if line.strip():
                    # Строку JSON превращаем в словарь-запись.
                    r = json.loads(line)
                    # Кладём запись в словарь под её ключом (если ключ повторяется, побеждает последняя).
                    self.done[self.key(r)] = r

    # @staticmethod — метод не использует self, это просто функция, «живущая» внутри класса.
    @staticmethod
    # Строит ключ записи — по нему узнаём, был ли уже такой запрос.
    def key(r: dict) -> tuple:
        # Температуру переводим в строку, чтобы 0.3, "0.3" и None сравнивались одинаково после чтения из файла.
        return (r["model"], r["prompt"], str(r["temperature"]), r["dataset"], r["pair_id"], r["repeat"])

    # Найти запись по параметрам. **k — параметры передаются по именам (model=..., prompt=... и т. д.).
    def get(self, **k) -> Optional[dict]:
        # Возвращаем запись или None, если такого запроса ещё не было.
        return self.done.get(self.key(k))

    # Добавить новую запись.
    def add(self, rec: dict) -> None:
        # Запоминаем в памяти.
        self.done[self.key(rec)] = rec
        # Открываем файл на ДОЗАПИСЬ ("a" — append: старое не стирается).
        with self.path.open("a", encoding="utf-8") as f:
            # Пишем запись одной строкой JSON и перевод строки.
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# Опросить модель по всем парам (каждую — repeats раз), используя журнал, чтобы не повторять уже сделанные запросы.
# progress=True — печатать ход работы каждые 20 пар.
def query_all(client: LLMClient, pairs: Sequence[CodePair], prompt_id: str, temperature: Optional[float],
              repeats: int, log: ResponseLog, progress: bool = True) -> List[List[dict]]:
    """Возвращает для каждой пары список записей (по числу повторов)."""
    # Итоговый список: для каждой пары — свой список записей.
    out = []
    # Идём по парам; i — порядковый номер с нуля, p — сама пара.
    for i, p in enumerate(pairs):
        # Записи для текущей пары.
        recs = []
        # Повторяем запрос repeats раз; rep — номер повтора (0, 1, ...).
        for rep in range(repeats):
            # Ключ этого запроса: модель, промпт, температура, набор данных, номер пары и номер повтора.
            key = dict(model=client.name, prompt=prompt_id, temperature=temperature,
                       dataset=p.dataset, pair_id=p.id, repeat=rep)
            # Смотрим, нет ли ответа в журнале.
            rec = log.get(**key)
            # Если нет — спрашиваем модель.
            if rec is None:
                # Собираем текст промпта для пары.
                prompt = build_prompt(prompt_id, p.code1, p.code2, p.language)
                # Засекаем время.
                t0 = time.perf_counter()
                # Пробуем получить ответ.
                try:
                    # Отправляем промпт модели.
                    r = client.generate(prompt, temperature)
                    # Сохраняем текст, задержку; ошибки нет.
                    text, lat, err = r.text, r.latency_s, None
                except Exception as e:  # сбой сети/модели не должен рушить прогон
                    # Ответа нет: пустой текст, время до сбоя и описание ошибки.
                    # Внимание: такая «пустая» запись тоже попадёт в журнал, и при перезапуске повторно спрашивать не будут.
                    text, lat, err = "", time.perf_counter() - t0, str(e)
                # Собираем запись: ключ (**key раскладывает его поля), правильный ответ, схожесть, диапазон,
                # текст ответа, вердикт из ответа (True/False/None), задержка, ошибка.
                rec = {**key, "label": p.label, "similarity": p.ensure_similarity(), "bin": p.bin,
                       "response": text, "verdict": parse_verdict(text), "latency_s": lat, "error": err}
                # Сохраняем запись в журнал (в файл и в память).
                log.add(rec)
            # Добавляем запись (новую или из журнала) в список текущей пары.
            recs.append(rec)
        # Список записей пары добавляем в общий результат.
        out.append(recs)
        # Каждые 20 пар (если включено) печатаем прогресс: модель, промпт, температура, сколько из скольких готово.
        if progress and (i + 1) % 20 == 0:
            # flush=True — печатать сразу, не дожидаясь накопления вывода.
            print(f"  {client.name} {prompt_id} T={temperature}: {i + 1}/{len(pairs)}", flush=True)
    # Возвращаем записи по всем парам.
    return out


# Записать список строк-словарей в CSV-файл, удобный для Excel.
def write_csv(rows: List[dict], path: Path) -> None:
    # Нечего писать — выходим (файл не создаётся).
    if not rows:
        # Просто возврат без результата.
        return
    # Создаём папку для файла, если её нет.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Собираем названия столбцов: все ключи всех строк, без повторов и в порядке первого появления.
    keys = list(dict.fromkeys(k for r in rows for k in r))
    # utf-8-sig: метка BOM, чтобы Excel распознал кодировку и не показывал кракозябры;
    # разделитель «;» — его Excel с русскими настройками использует для CSV по умолчанию
    # Открываем файл на запись; newline="" — требование модуля csv, чтобы не появлялись лишние пустые строки.
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        # Создаём «писателя» CSV, который принимает словари; столбцы — keys, разделитель — точка с запятой.
        w = csv.DictWriter(f, fieldnames=keys, delimiter=";")
        # Пишем строку заголовков.
        w.writeheader()
        # десятичная запятая: иначе Excel с русскими настройками читает 2.5 как дату «02.май»
        # Для каждой строки: дробные числа превращаем в текст с запятой вместо точки, остальное оставляем как есть; пишем все строки.
        w.writerows([{k: (str(v).replace(".", ",") if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


# Эксперимент RQ1: точность. Для каждой модели, каждого набора данных и каждого промпта — по одному запросу на пару.
# datasets — словарь «имя набора -> список пар»; out_dir — папка для результатов.
def run_rq1(clients: Iterable[LLMClient], datasets: Dict[str, List[CodePair]], prompts: Sequence[str],
            temperature: float, out_dir: Path) -> List[dict]:
    """RQ1: точность выявления клонов по наборам и диапазонам схожести (1 запрос на пару)."""
    # Папка результатов как Path.
    out_dir = Path(out_dir)
    # Открываем (или создаём) журнал ответов в этой папке.
    log = ResponseLog(out_dir / "responses.jsonl")
    # rows — сводная таблица; bin_rows — таблица с разбивкой по диапазонам схожести.
    rows, bin_rows = [], []
    # Перебираем модели...
    for client in clients:
        # ...наборы данных...
        for ds_name, pairs in datasets.items():
            # ...и промпты (все сочетания).
            for pid in prompts:
                # Получаем ответы модели по всем парам (1 повтор).
                recs = query_all(client, pairs, pid, temperature, 1, log)
                # Правильные ответы.
                y = [p.label for p in pairs]
                # Ответы модели: у каждой пары берём вердикт её единственной записи.
                pred = [r[0]["verdict"] for r in recs]
                # Матрица ошибок и метрики (непонятные ответы None исключаются, как у авторов статьи).
                sc = confusion(y, pred)
                # Добавляем строку сводки: модель, набор, промпт, число пар и все метрики (**sc.as_row() раскладывает их).
                rows.append({"model": client.name, "dataset": ds_name, "prompt": pid,
                             "n": len(pairs), **sc.as_row(),
                             # Дополнительно F1, если непонятные ответы считать ответом «нет» (более строгая оценка).
                             "f1_none_as_no": round(confusion(y, pred, unknown_as=False).f1, 3),
                             # Среднее время ответа модели. Внимание: при пустом наборе пар будет деление на ноль.
                             "mean_latency_s": round(sum(r[0]["latency_s"] for r in recs) / len(recs), 3)})
                # Те же метрики отдельно по каждому диапазону схожести.
                for b, s in scores_by_bin(y, pred, [p.bin for p in pairs]).items():
                    # Строка таблицы по диапазону: модель, набор, промпт, диапазон и метрики.
                    bin_rows.append({"model": client.name, "dataset": ds_name, "prompt": pid, "bin": b, **s.as_row()})
    # Сохраняем сводку в CSV.
    write_csv(rows, out_dir / "rq1_summary.csv")
    # Сохраняем разбивку по диапазонам в CSV.
    write_csv(bin_rows, out_dir / "rq1_by_bin.csv")
    # Возвращаем сводку (её печатает скрипт эксперимента).
    return rows


# Эксперимент RQ2: стабильность. Каждую пару спрашиваем repeats раз при разных температурах.
# Строки описания ниже: если в списке температур стоит 'max', подставляется максимальная температура модели.
def run_rq2(clients: Iterable[LLMClient], pairs: List[CodePair], prompts: Sequence[str],
            temperatures: Sequence, repeats: int, out_dir: Path) -> List[dict]:
    """RQ2: согласованность ответов при repeats повторных запросах и разных температурах.
    Значение 'max' в temperatures заменяется на максимальную температуру модели."""
    # Папка результатов как Path.
    out_dir = Path(out_dir)
    # Журнал ответов (тот же файл, что и в RQ1, если папка та же).
    log = ResponseLog(out_dir / "responses.jsonl")
    # Строки итоговой таблицы.
    rows = []
    # Правильные ответы (одни и те же для всех моделей).
    y = [p.label for p in pairs]
    # Перебираем модели...
    for client in clients:
        # ...и температуры.
        for t in temperatures:
            # 'max' заменяем на максимум этой модели (2.0 для Llama, 1.0 для остальных), иначе берём число как есть.
            temp = client.max_temperature if t == "max" else t
            # Если у клиента есть признак is_reasoning и он True (модели o1/o3) —
            if getattr(client, "is_reasoning", False):
                temp = None  # o3-mini: температура не настраивается
            # Перебираем промпты.
            for pid in prompts:
                # Получаем repeats ответов на каждую пару.
                recs = query_all(client, pairs, pid, temp, repeats, log)
                # Превращаем записи в списки вердиктов: для каждой пары — [ответ1, ответ2, ...].
                runs = [[r["verdict"] for r in rr] for rr in recs]
                # Кривая согласованности: для k = 2..repeats доля пар, где первые k ответов совпали.
                curve = consistency_curve(runs, repeats)
                # F1 по каждой попытке отдельно (f1s) и разброс между лучшей и худшей (f1_rng).
                f1_rng, f1s = f1_range_over_repeats(y, runs)
                # Строка таблицы: модель, промпт, температура, cons@2, cons@3, ... (по кривой),
                rows.append({"model": client.name, "prompt": pid, "temperature": temp,
                             **{f"cons@{k}": v for k, v in curve.items()},
                             # средний F1 по попыткам и разброс F1.
                             "f1_mean": round(sum(f1s) / len(f1s), 3), "f1_range": round(f1_rng, 3)})
            # Если температура не настраивается (None), остальные температуры дали бы то же самое —
            if temp is None:
                # поэтому прекращаем перебор температур для этой модели.
                break
    # Сохраняем таблицу согласованности в CSV.
    write_csv(rows, out_dir / "rq2_consistency.csv")
    # Возвращаем строки таблицы.
    return rows


# Дополнительный эксперимент: оценка двухэтапной схемы «счётчик схожести -> модель» по уже готовому журналу RQ1 (без новых запросов).
# grid_low и grid_high — перебираемые значения нижнего и верхнего порогов;
# lexical_thresholds — пороги для сравнения с вариантом «только счётчик схожести, без модели».
def run_two_stage_offline(responses_path: Path, model: str, prompt: str, dataset: str,
                          grid_low: Sequence[float], grid_high: Sequence[float], out_dir: Path,
                          lexical_thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.8)) -> List[dict]:
    """Дополнительный эксперимент: схема «детектор -> LLM» по журналу ответов RQ1."""
    # Читаем все непустые строки журнала как записи.
    recs = [json.loads(l) for l in Path(responses_path).open(encoding="utf-8") if l.strip()]
    # Оставляем только записи нужной модели, промпта и набора данных, и только первый повтор (repeat == 0).
    recs = [r for r in recs if r["model"] == model and r["prompt"] == prompt
            and r["dataset"] == dataset and r["repeat"] == 0]
    # Если ничего не нашлось —
    if not recs:
        # сообщаем понятной ошибкой.
        raise ValueError("В журнале нет ответов для указанных модели/промпта/набора")
    # Схожесть каждой пары.
    sims = [r["similarity"] for r in recs]
    # Правильные ответы.
    y = [r["label"] for r in recs]
    # Ответы модели.
    pred = [r["verdict"] for r in recs]
    # Время ответа модели по каждой паре.
    lat = [r["latency_s"] for r in recs]
    # Метрики варианта «модель для всех пар» — точка отсчёта для сравнения.
    full = confusion(y, pred)
    # Первая строка таблицы: «LLM для всех пар». Порогов нет («-»), F1/точность/полнота,
    # доля пар, ушедших в модель = 1 (все), экономия вызовов и времени = 0.
    rows = [{"scheme": "LLM для всех пар", "low": "-", "high": "-", "f1": round(full.f1, 3),
             "precision": round(full.precision, 3), "recall": round(full.recall, 3),
             "llm_share": 1.0, "calls_saved": 0.0, "time_saved": 0.0}]
    # Для каждого порога варианта «только счётчик»:
    for th in lexical_thresholds:
        # считаем метрики (клон, если схожесть не ниже порога);
        s = lexical_only(sims, y, th)
        # строка таблицы: модель не используется вовсе, поэтому доля в модель 0, экономия вызовов и времени 100%.
        rows.append({"scheme": f"только детектор, порог {th}", "low": th, "high": th, "f1": round(s.f1, 3),
                     "precision": round(s.precision, 3), "recall": round(s.recall, 3),
                     "llm_share": 0.0, "calls_saved": 1.0, "time_saved": 1.0})
    # Перебираем все сочетания нижнего...
    for lo in grid_low:
        # ...и верхнего порогов.
        for hi in grid_high:
            # Берём только осмысленные сочетания (нижний не выше верхнего).
            if lo <= hi:
                # Оцениваем двухэтапную схему с этими порогами и добавляем строку (**...раскладывает словарь результатов).
                rows.append({"scheme": "двухэтапная", **simulate_offline(sims, y, pred, lat, lo, hi)})
    # Сохраняем таблицу в CSV; в имени файла двоеточия модели заменяем на «_» (в Windows «:» в именах файлов запрещено).
    write_csv(rows, Path(out_dir) / f"two_stage_{model.replace(':', '_')}_{prompt}_{dataset}.csv")
    # Возвращаем строки таблицы.
    return rows
