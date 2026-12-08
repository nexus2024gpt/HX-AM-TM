"""Оценка прогонов протокола 0002 и вердикт (§8, §9; правила записаны до открытия и не меняются после).

    python -m p0002.report --run <run_id>              # один раз на прогон из замка: scores.json, report.md
    python -m p0002.report --verdict --out файл.md     # вердикт по четырём порогам (после оценки всех)

**Меры:** Брайер и скилл модели против каждого из б1–б6; основной интервал — бутстреп **блоками по 7 дней**
t0 (500 повторов, зерно 20261208); блоки 1 и 14 дней — для сравнения (против б5, б6). Разложение Мёрфи, AUC,
лог-потеря, калибровка — с перекалибровкой и без (`p_model_raw`). Точность в топ-100 по месяцам — только отчёт.
CRPS лага — как в 0001.

**Правило при пороге θ (§9):** «коридоры работают», если скилл против б5 > 0 **и** против б6 > 0, и в обоих
случаях нижняя граница 95 % недельного интервала > 0. **Вердикт:** `supported` — при всех четырёх порогах,
`stop` — ни при одном, `not_robust` — иначе.

**Один заход:** оценивается только прогон, перечисленный в замке; `scores.json` не перезаписывается; хэш
выборки отложенного периода сверяется с `run.json`.

@invariant: оценка прогона — один раз; правило вердикта не зависит от результата
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from collect.config import Settings
from forecast import run as rn
from ledger import report as r1
from ledger import score as sc
from p0002 import lock

BASES = {i: f"p_base{i}" for i in range(1, 7)}
FORECASTERS = ("p_model", "p_model_raw", *BASES.values(), "p_base5_raw", "p_base6_raw")
MAIN_BLOCK = 7
COMPARE_BLOCKS = (1, 14)
N_BOOT = 500
TOP_N = 100


def skill_block(preds: pd.DataFrame, model: str, ref: str, block: int, n_boot: int) -> dict:
    b = sc.bootstrap_brier_skill(
        preds["t0"].to_numpy(), preds[model].to_numpy(), preds[ref].to_numpy(), preds["y"].to_numpy(),
        n_boot, block_days=block,
    )  # fmt: skip
    return {"skill": b["skill"], "lo": b["lo"], "hi": b["hi"], "blocks": b["days"]}


def corridors_work(skill: dict) -> bool:
    """Правило §9: против б5 и б6 точка > 0 и нижняя граница недельного интервала > 0."""
    return all(skill[f"vs_{i}"]["skill"] > 0 and skill[f"vs_{i}"]["lo"] > 0 for i in (5, 6))


def score_predictions(preds: pd.DataFrame, train_pos: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    """Все меры прогона 0002 и правило «коридоры работают»."""
    y = preds["y"].to_numpy()
    out: dict = {
        "rows": len(preds),
        "positives": int(y.sum()),
        "base_rate": float(y.mean()),
        "forecasters": {n: r1.forecaster_scores(preds[n].to_numpy(), y) for n in FORECASTERS},
        "skill": {f"vs_{i}": skill_block(preds, "p_model", ref, MAIN_BLOCK, n_boot) for i, ref in BASES.items()},
        "skill_compare_blocks": {
            f"vs_{i}_block{blk}": skill_block(preds, "p_model", BASES[i], blk, n_boot)
            for i in (5, 6) for blk in COMPARE_BLOCKS
        },
        "skill_without_recalibration": {
            f"vs_{i}": skill_block(preds, "p_model_raw", f"p_base{i}_raw", MAIN_BLOCK, n_boot) for i in (5, 6)
        },
    }  # fmt: skip
    month = preds["t0"].dt.strftime("%Y-%m")
    out["windows"] = {
        m: {"rows": len(g), "base_rate": float(g["y"].mean()),
            "top_n_precision": float(sc.precision_at_n(g["p_model"].to_numpy(), g["y"].to_numpy(), TOP_N))}
        for m, g in preds.groupby(month)
    }  # fmt: skip
    pos = preds[preds["y"] == 1]
    if len(pos) and len(train_pos):
        out["tau_crps"] = sc.crps_tau(train_pos[["a", "b", "tau"]], pos[["a", "b", "tau"]])
    out["criteria"] = {"corridors_work": corridors_work(out["skill"])}
    return out


def verdict(per_theta: dict[str, dict]) -> dict:
    """Вердикт по порогам: supported / stop / not_robust."""
    ok = {k: bool(s["criteria"]["corridors_work"]) for k, s in per_theta.items()}
    if ok and all(ok.values()):
        word = "supported"
    elif not any(ok.values()):
        word = "stop"
    else:
        word = "not_robust"
    return {"per_theta": ok, "verdict": word}


def render_markdown(scores: dict, title: str) -> str:
    out = [f"# {title}", "", f"Строк {scores['rows']:,}, положительных {scores['positives']:,}, "
           f"частота цели {scores['base_rate']:.3%}.".replace(",", " "), "",
           "| против | скилл | 95 % (недели) | блоков |", "|---|---|---|---|"]  # fmt: skip
    for i in BASES:
        s = scores["skill"][f"vs_{i}"]
        out.append(
            f"| б{i} | {s['skill']:+.4%} | [{s['lo']:+.4%}; {s['hi']:+.4%}] | {s['blocks']} |"
        )
    out += [
        "",
        "Сравнение блоков (б5, б6) и без перекалибровки:",
        "",
        "| что | скилл | 95 % |",
        "|---|---|---|",
    ]
    for name, s in {**scores["skill_compare_blocks"],
                    **{f"{k}_raw": v for k, v in scores["skill_without_recalibration"].items()}}.items():  # fmt: skip
        out.append(f"| {name} | {s['skill']:+.4%} | [{s['lo']:+.4%}; {s['hi']:+.4%}] |")
    out += ["", "| прогнозист | Брайер | AUC | надёжность | разрешение |", "|---|---|---|---|---|"]
    for name, f in scores["forecasters"].items():
        auc = "—" if f["auc"] is None else f"{f['auc']:.3f}"
        m = f["murphy"]
        out.append(
            f"| {name} | {f['brier']:.6f} | {auc} | {m['reliability']:.2e} | {m['resolution']:.2e} |"
        )
    out += [
        "",
        f"**Коридоры работают (правило §9): {'да' if scores['criteria']['corridors_work'] else 'нет'}.**",
    ]
    return "\n".join(out)


def verdict_markdown(per_theta: dict[str, dict]) -> str:
    v = verdict(per_theta)
    lines = ["| θ | б5: скилл [95 %] | б6: скилл [95 %] | коридоры работают |", "|---|---|---|---|"]
    for k, s in per_theta.items():
        cells = [f"{s['skill'][f'vs_{i}']['skill']:+.4%} [{s['skill'][f'vs_{i}']['lo']:+.4%}; "
                 f"{s['skill'][f'vs_{i}']['hi']:+.4%}]" for i in (5, 6)]  # fmt: skip
        lines.append(f"| {k} | {cells[0]} | {cells[1]} | {'да' if v['per_theta'][k] else 'нет'} |")
    return "\n".join(lines) + f"\n\n**Вердикт: `{v['verdict']}`.**"


def score_run(data_dir: Path, rid: str) -> Path:
    """Оценить прогон из замка один раз."""
    record = lock.read(data_dir)
    if rid not in record["run_ids"].values():
        raise PermissionError(f"{rid} нет в замке периода: оценивать нечего")
    out_dir = data_dir / "runs" / rid
    if (out_dir / "scores.json").exists():
        raise FileExistsError(f"{rid} уже оценён: оценка — один раз")
    run = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    holdout = data_dir / "derived" / "p0002" / "samples" / run["holdout"]["file"]
    if rn.sha256_file(holdout) != run["holdout"]["sha256"]:
        raise RuntimeError("выборка отложенного периода изменилась после прогона")
    preds = pd.read_parquet(out_dir / "predictions.parquet")
    train = pd.read_parquet(data_dir / "derived" / "p0002" / "samples" / run["train"]["file"])
    scores = score_predictions(preds, train[train["y"] == 1])
    scores["run_id"] = rid
    (out_dir / "scores.json").write_text(
        json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "report.md").write_text(
        render_markdown(scores, f"Прогон {rid}") + "\n", encoding="utf-8"
    )
    return out_dir


def dev_summary(preds: pd.DataFrame, key: str, n_boot: int = N_BOOT) -> str:
    """Отладка внутри обучения: те же меры, файлов не пишет."""
    scores = score_predictions(preds, pd.DataFrame(columns=["a", "b", "tau"]), n_boot)
    return render_markdown(scores, f"[dev, внутри обучения] θ = {key}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Оценка прогонов протокола 0002")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", help="run_id из замка")
    mode.add_argument("--verdict", action="store_true", help="вердикт по оценённым прогонам замка")
    ap.add_argument("--out", help="markdown-файл вердикта")
    args = ap.parse_args(argv)
    data_dir = Settings.load().data_dir
    if args.run:
        sys.stdout.write(f"оценено: {score_run(data_dir, args.run)}\n")
        return 0
    rids = lock.read(data_dir)["run_ids"]
    per = {
        k: json.loads((data_dir / "runs" / rid / "scores.json").read_text(encoding="utf-8"))
        for k, rid in rids.items()
    }
    text = verdict_markdown(per)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
