"""Оценка прогона бэктеста: меры, скользящие окна, критерии протокола, `scores.json` и `report.md` (PIPELINE, шаг 7).

    python -m ledger.report --run <run_id>                     # ОДИН раз: меры на отложенном периоде
    python -m ledger.report --verdict <run1> <run2> ... --out F   # вердикт по четырём порогам
    python -m ledger.report --dev --theta 90                   # проверка кода на обучении, файлы не пишутся

**Правила вердикта записаны здесь до запуска на отложенном периоде** (протокол §8–§10, §14; решения
реализации, принятые заранее и не подлежащие изменению после взгляда на результат — TM-8):

- **Скользящие окна** — календарные месяцы t0 отложенного периода (январь–июнь 2025). Модель при этом
  **не переобучается**: одна подгонка на обучении, окна — разрезы одних и тех же прогнозов.
- **Критерий А** (Брайер): скилл модели > 0 против **каждого** из трёх базовых уровней на всём периоде проверки
  (точечная оценка; интервал бутстрепа по дням приводится рядом и в критерий не входит).
- **Критерий Б** (топ-N): N = 100; точность модели в топ-100 прогнозов строго выше частоты цели в окне в
  **каждом** окне (окно без положительных строк критерий не выполняет).
- **Порог успеха** (§10): А **или** Б. **Вывод по H1** — по четырём порогам θ (90, 200, 500, θ_c): если успех при всех —
  `supported`; если ни при одном — `stop` (класс трендов пересматривается, результат отрицательный и
  публикуется); иначе — `not_robust`: вывод не засчитывается (протокол: вывод должен сохраняться при всех
  четырёх).
- Мера «когда» — CRPS лага τ (`ledger.score.crps_tau`); в вердикт не входит, приводится в отчёте.

**Один заход.** `--run` отказывается писать, если `scores.json` у прогона уже есть: период проверки оценивается
один раз (протокол §7). Целостность: хэш выборки должен совпасть с записанным в `run.json`.
Отчёт `report.md` — только таблицы и механическая строка вердикта; интерпретация — отдельным документом
человека. Режим `--dev` на отложенный период не заходит.

@invariant: меры на проверке считаются ровно один раз на прогон; числа отчёта пишет код (TM-2)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from collect.config import Settings
from explain import features as ft
from forecast import run as rn
from ledger import score as sc

BASELINES = ("p_base1", "p_base2", "p_base3")
FORECASTERS = ("p_model", *BASELINES)
TITLES = {
    "p_model": "модель",
    "p_base1": "б1 константа",
    "p_base2": "б2 число стран",
    "p_base3": "б3 прошлый коридор",
}
TOP_N = 100
N_BOOT = 500


def _f(x: float) -> float:
    return float(x)


def forecaster_scores(p: np.ndarray, y: np.ndarray) -> dict:
    """Меры одного прогнозиста на всём периоде."""
    return {
        "brier": _f(sc.brier(p, y)),
        "log_loss": _f(sc.log_loss(p, y)),
        "auc": _f(sc.auc(p, y)) if 0 < y.sum() < len(y) else None,
        "murphy": {k: _f(v) for k, v in sc.murphy(p, y).items()},
        "top_n_precision": _f(sc.precision_at_n(p, y, TOP_N)),
        "calibration": [
            {"n": int(r.n), "mean_p": _f(r.mean_p), "mean_y": _f(r.mean_y)}
            for r in sc.calibration_table(p, y).itertuples()
        ],
    }


def window_scores(sub: pd.DataFrame) -> dict:
    """Окно: скилл модели против базовых уровней и точность в топ-100 против частоты цели."""
    y = sub["y"].to_numpy()
    base_rate = _f(y.mean())
    bs_model = sc.brier(sub["p_model"].to_numpy(), y)
    out = {"rows": len(sub), "positives": int(y.sum()), "base_rate": base_rate}
    for i, name in enumerate(BASELINES, 1):
        out[f"skill_vs_{i}"] = _f(sc.skill(bs_model, sc.brier(sub[name].to_numpy(), y)))
    precision = _f(sc.precision_at_n(sub["p_model"].to_numpy(), y, TOP_N)) if len(sub) else 0.0
    out["top_n_precision"] = precision
    out["top_n_beats_base"] = bool(y.sum() > 0 and precision > base_rate)
    return out


def score_predictions(preds: pd.DataFrame, train_pos: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Все меры прогона: общие, с интервалами, по окнам, CRPS лага и критерии протокола."""
    y = preds["y"].to_numpy()
    days = preds["t0"].to_numpy()
    out: dict = {
        "rows": len(preds),
        "positives": int(y.sum()),
        "base_rate": _f(y.mean()),
        "forecasters": {n: forecaster_scores(preds[n].to_numpy(), y) for n in FORECASTERS},
        "skill": {},
    }
    for i, name in enumerate(BASELINES, 1):
        b = sc.bootstrap_brier_skill(
            days, preds["p_model"].to_numpy(), preds[name].to_numpy(), y, n_boot
        )
        out["skill"][f"vs_{i}"] = {k: _f(v) for k, v in b.items() if k != "days"} | {
            "days": b["days"]
        }
    month = preds["t0"].dt.strftime("%Y-%m")
    out["windows"] = {m: window_scores(g) for m, g in preds.groupby(month)}
    pos = preds[preds["y"] == 1]
    if len(pos) and len(train_pos):
        out["tau_crps"] = sc.crps_tau(train_pos[["a", "b", "tau"]], pos[["a", "b", "tau"]])
    crit_a = all(out["skill"][f"vs_{i}"]["skill"] > 0 for i in (1, 2, 3))
    crit_b = all(w["top_n_beats_base"] for w in out["windows"].values())
    out["criteria"] = {"A_brier_skill_all_baselines": crit_a, "B_top_n_every_window": crit_b,
                       "success": crit_a or crit_b}  # fmt: skip
    return out


def verdict(per_theta: dict[str, dict]) -> dict:
    """Вердикт по порогам: supported — успех при всех; stop — ни при одном; иначе not_robust."""
    flags = {k: bool(v["criteria"]["success"]) for k, v in per_theta.items()}
    if flags and all(flags.values()):
        status = "supported"
    elif not any(flags.values()):
        status = "stop"
    else:
        status = "not_robust"
    return {"status": status, "success_by_theta": flags}


def render_markdown(scores: dict, title: str) -> str:
    """Таблицы отчёта; без интерпретации."""
    out = [f"# {title}", "",
           f"Строк {scores['rows']:,}, исходов 1: {scores['positives']:,}, частота цели {scores['base_rate']:.3%}.".replace(",", " "),
           "", "## Меры по прогнозистам", "",
           "| прогнозист | Брайер | лог-потеря | AUC | топ-100 точность | надёжность | разрешение | неопределённость |",
           "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for n in FORECASTERS:
        f = scores["forecasters"][n]
        auc = "—" if f["auc"] is None else f"{f['auc']:.3f}"
        m = f["murphy"]
        out.append(f"| {TITLES[n]} | {f['brier']:.6f} | {f['log_loss']:.5f} | {auc} | {f['top_n_precision']:.2%} | "
                   f"{m['reliability']:.2e} | {m['resolution']:.2e} | {m['uncertainty']:.2e} |")  # fmt: skip
    out += ["", "## Брайер-скилл модели против базовых уровней (95 %-й интервал — блочный бутстреп по дням)", "",
            "| базовый уровень | скилл | интервал | дней |", "|---|---|---|---|"]  # fmt: skip
    for i in (1, 2, 3):
        s = scores["skill"][f"vs_{i}"]
        out.append(
            f"| {TITLES[f'p_base{i}']} | {s['skill']:+.4f} | [{s['lo']:+.4f}; {s['hi']:+.4f}] | {s['days']} |"
        )
    out += ["", f"## Скользящие окна (календарные месяцы; топ-N = {TOP_N})", "",
            "| окно | строк | исходов 1 | частота цели | скилл против б1 | против б2 | против б3 | топ-100 точность | выше частоты |",
            "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for m, w in scores["windows"].items():
        out.append(f"| {m} | {w['rows']:,} | {w['positives']:,} | {w['base_rate']:.3%} | {w['skill_vs_1']:+.4f} | "
                   f"{w['skill_vs_2']:+.4f} | {w['skill_vs_3']:+.4f} | {w['top_n_precision']:.2%} | "
                   f"{'да' if w['top_n_beats_base'] else 'нет'} |".replace(",", " "))  # fmt: skip
    if "tau_crps" in scores:
        c = scores["tau_crps"]
        out += ["", "## Мера «когда»: CRPS лага τ (строки, где событие случилось)", "",
                "| модель (по паре A → B) | общее распределение | скилл | строк | пар с собственным распределением |",
                "|---|---|---|---|---|",
                f"| {c['model']:.4f} | {c['baseline']:.4f} | {c['skill']:+.4f} | {c['n']} | {c['pairs_with_own_cdf']} |"]  # fmt: skip
    out += [
        "",
        "## Калибровка модели (корзины равной численности)",
        "",
        "| корзина | строк | средний прогноз | доля исходов 1 |",
        "|---|---|---|---|",
    ]
    for i, r in enumerate(scores["forecasters"]["p_model"]["calibration"], 1):
        out.append(
            f"| {i} | {r['n']:,} | {r['mean_p']:.4%} | {r['mean_y']:.4%} |".replace(",", " ")
        )
    c = scores["criteria"]
    out += ["", "## Критерии протокола (механически)", "",
            f"- А. Брайер-скилл > 0 против каждого базового уровня: **{'да' if c['A_brier_skill_all_baselines'] else 'нет'}**",
            f"- Б. Топ-{TOP_N} выше частоты цели в каждом окне: **{'да' if c['B_top_n_every_window'] else 'нет'}**",
            f"- Успех при данном пороге (А или Б): **{'да' if c['success'] else 'нет'}**"]  # fmt: skip
    return "\n".join(out)


def verdict_markdown(per_theta: dict[str, dict]) -> str:
    v = verdict(per_theta)
    out = ["# Вердикт по четырём порогам (протокол 0001, ред. 3)", "",
           "| θ | А: скилл > 0 против всех трёх | Б: топ-100 в каждом окне | успех |", "|---|---|---|---|"]  # fmt: skip

    def yes(flag: bool) -> str:
        return "да" if flag else "нет"

    for key, s in per_theta.items():
        c = s["criteria"]
        out.append(
            f"| {key} | {yes(c['A_brier_skill_all_baselines'])} | {yes(c['B_top_n_every_window'])} | {yes(c['success'])} |"
        )
    text = {
        "supported": "успех при всех четырёх порогах — вывод засчитывается",
        "stop": "ни при одном пороге — стоп: класс трендов пересматривается, результат отрицательный",
        "not_robust": "успех не при всех порогах — вывод не засчитывается (должен сохраняться при всех четырёх)",
    }
    out += ["", f"**Механический итог: `{v['status']}`** — {text[v['status']]}."]  # fmt: skip
    return "\n".join(out)


def score_run(data_dir: Path, rid: str) -> Path:
    """Оценить прогон ОДИН раз: записать `scores.json` и `report.md` рядом с `predictions.parquet`."""
    run_dir = data_dir / "runs" / rid
    if (run_dir / "scores.json").exists():
        raise FileExistsError(
            f"прогон {rid} уже оценён: период проверки оценивается один раз (протокол §7)"
        )
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    sample_path = ft.samples_dir(data_dir) / run["input"]["file"]
    if rn.sha256_file(sample_path) != run["input"]["sha256"]:
        raise RuntimeError("выборка изменилась после прогона: хэш не совпадает с run.json")
    preds = pd.read_parquet(run_dir / "predictions.parquet")
    sample = pd.read_parquet(sample_path, columns=["split", "y", "a", "b", "tau"])
    train_pos = sample[(sample["split"] == "train") & (sample["y"] == 1)][["a", "b", "tau"]]
    scores = score_predictions(preds, train_pos)
    scores["run_id"] = rid
    scores["theta"] = run["theta"]
    scores["scored_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    (run_dir / "scores.json").write_text(
        json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (run_dir / "report.md").write_text(
        render_markdown(scores, f"Оценка прогона {rid}") + "\n", encoding="utf-8"
    )
    return run_dir


def dev_report(data_dir: Path, key: str) -> str:
    """Тот же отчёт на отладочном разбиении ВНУТРИ обучения (отложенный период не читается)."""
    sample = rn.load_sample(data_dir, key)
    fit_mask, valid_mask = rn.inner_masks(sample)
    preds, _ = rn.fit_and_predict(sample, fit_mask, valid_mask, rn.INNER_END)
    train_pos = sample[fit_mask & (sample["y"] == 1)][["a", "b", "tau"]]
    return render_markdown(
        score_predictions(preds, train_pos), f"[отладка внутри обучения] θ = {key}"
    )


def read_predictions(data_dir: Path, rid: str) -> tuple[str, pd.DataFrame]:
    """Прогнозы прогона (только чтение) и порог θ из `run.json`."""
    run_dir = data_dir / "runs" / rid
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    return run["theta"], pd.read_parquet(run_dir / "predictions.parquet")


ADDED_AFTER_OPENING = (
    "Добавлено **после открытия проверки** (ревью итога, §6 п. 2 и 4): более консервативная оценка "
    "неопределённости и сравнение с жёсткой константой на уже оценённых прогнозах; вердикт не меняет, "
    "модель и критерии не затронуты."
)


def hindsight_markdown(runs: dict[str, pd.DataFrame]) -> str:
    """Таблица: скилл модели против константы «задним числом» (r(1 − r)), по порогам."""
    out = [
        ADDED_AFTER_OPENING,
        "",
        "| θ | частота цели r | r(1 − r) | Брайер б1 | Брайер модели | скилл против константы задним числом |",
        "|---|---|---|---|---|---|",
    ]
    for key, preds in runs.items():
        y = preds["y"].to_numpy()
        h = sc.hindsight_constant_skill(preds["p_model"].to_numpy(), y)
        b1 = sc.brier(preds["p_base1"].to_numpy(), y)
        out.append(
            f"| {key} | {h['rate']:.5%} | {h['brier_hindsight']:.6f} | {b1:.6f} | "
            f"{h['brier_model']:.6f} | **{h['skill']:+.2%}** |"
        )
    return "\n".join(out)


def weekly_markdown(
    runs: dict[str, pd.DataFrame], scores: dict[str, dict], block_days: int = 7
) -> str:
    """Интервалы Брайер-скилла: блоки по дням (записаны при оценке) и по неделям (тот же бутстреп)."""
    out = [
        ADDED_AFTER_OPENING,
        "",
        f"| θ | базовый уровень | скилл | интервал, блок 1 день (при оценке) | интервал, блок {block_days} дн. | касается 0 |",
        "|---|---|---|---|---|---|",
    ]
    for key, preds in runs.items():
        y = preds["y"].to_numpy()
        days = preds["t0"].to_numpy()
        for i, name in enumerate(BASELINES, 1):
            daily = scores[key]["skill"][f"vs_{i}"]
            wk = sc.bootstrap_brier_skill(
                days, preds["p_model"].to_numpy(), preds[name].to_numpy(), y, block_days=block_days
            )
            touches = "ДА" if wk["lo"] <= 0 <= wk["hi"] else "нет"
            out.append(
                f"| {key} | {TITLES[name]} | {wk['skill']:+.4f} | [{daily['lo']:+.4f}; {daily['hi']:+.4f}] | "
                f"[{wk['lo']:+.4f}; {wk['hi']:+.4f}] ({wk['days']} бл.) | {touches} |"
            )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Оценка прогонов протокола 0001")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", help="run_id: оценить прогон на отложенном периоде (один раз)")
    mode.add_argument(
        "--verdict", nargs="+", metavar="RUN_ID", help="run_id четырёх прогонов (по порогам)"
    )
    mode.add_argument("--dev", action="store_true", help="отчёт на обучении, файлы не пишутся")
    mode.add_argument(
        "--hindsight",
        nargs="+",
        metavar="RUN_ID",
        help="скилл против константы задним числом (только чтение)",
    )
    mode.add_argument(
        "--weekly",
        nargs="+",
        metavar="RUN_ID",
        help="интервалы скилла блоками по неделям (только чтение)",
    )
    ap.add_argument("--theta", choices=rn.KEYS, default="90")
    ap.add_argument("--out", help="файл для вердикта (с --verdict)")
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    if args.dev:
        sys.stdout.write(dev_report(data_dir, args.theta) + "\n")
    elif args.run:
        sys.stdout.write(f"оценено: {score_run(data_dir, args.run)}\n")
    elif args.hindsight:
        runs = dict(read_predictions(data_dir, r) for r in args.hindsight)
        sys.stdout.write(hindsight_markdown(runs) + "\n")
    elif args.weekly:
        runs = dict(read_predictions(data_dir, r) for r in args.weekly)
        scores = {
            k: json.loads((data_dir / "runs" / r / "scores.json").read_text(encoding="utf-8"))
            for k, r in zip(runs, args.weekly, strict=True)
        }
        sys.stdout.write(weekly_markdown(runs, scores) + "\n")
    else:
        per_theta = {}
        for rid in args.verdict:
            s = json.loads((data_dir / "runs" / rid / "scores.json").read_text(encoding="utf-8"))
            per_theta[s["theta"]] = s
        text = verdict_markdown(per_theta)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
