"""Собирает один завершённый опыт из logs/ и обновляет таблицу и графики."""
import argparse
import csv
import json
import re
import shutil
import struct
import zipfile
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def varint(data, pos):
    value = 0
    for shift in range(0, 70, 7):
        byte = data[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
    raise ValueError("Повреждён varint в журнале TensorBoard")


def fields(data):
    """Поля protobuf Event и Summary без зависимости от TensorFlow на Mac."""
    pos = 0
    while pos < len(data):
        tag, pos = varint(data, pos)
        wire = tag & 7
        if wire == 0:
            value, pos = varint(data, pos)
        else:
            if wire == 2:
                size, pos = varint(data, pos)
            else:
                size = {1: 8, 5: 4}[wire]
            value = data[pos:pos + size]
            pos += size
        yield tag >> 3, value


def training_history(files):
    """После отката к чекпоинту заменяем весь хвост предыдущей кривой."""
    points, sessions = {}, []
    for path in sorted(files):
        start = first = last = None
        values = {}
        compute = 0.0
        with path.open("rb") as stream:
            while header := stream.read(12):
                size, = struct.unpack("<Q4x", header)
                event = dict(fields(stream.read(size)))
                if len(stream.read(4)) != 4:
                    raise ValueError(f"Неполная запись в {path}")
                wall, = struct.unpack("<d", event[1])
                if start is None:
                    start = wall
                step = event.get(2, 0)
                for key, raw in fields(event.get(5, b"")):
                    if key != 1:
                        continue
                    scalar = dict(fields(raw))
                    tag = scalar.get(1)
                    if tag == b"Training/mean_reward":
                        values[step] = struct.unpack("<f", scalar[2])[0]
                    elif tag in (b"Performance/collection_time", b"Performance/learning_time"):
                        compute += struct.unpack("<f", scalar[2])[0]
                        if first is None:
                            first = step
                        last = step
        if first is None:
            continue
        if first > (sessions[-1][2] + 1 if sessions else 0):
            raise ValueError(f"Пропущены итерации перед {path.name}")
        sessions.append((path.name, first, last, round(wall - start, 3), round(compute, 3)))
        points = {k: v for k, v in points.items() if k < first}
        points.update(values)
    return dict(sorted(points.items())), sessions


def episodes(path):
    log = path.read_text()
    rows = re.findall(
        r"Эпизод (\d+)/10: reward = ([-.\d]+), захват: (.), успех: (.) "
        r"\(расстояние до цели = ([.\d]+) м, threshold = 0\.05 м\)", log)
    if [int(r[0]) for r in rows] != list(range(1, 11)):
        raise ValueError(f"Ожидалось 10 эпизодов в {path}")
    return [(int(i), float(r), g == "✔", s == "✔", round(float(d)*1000))
            for i, r, g, s, d in rows]


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def collect(name, training_only=False):
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("Укажите имя папки эксперимента")
    src = ROOT / "logs" / name
    run = json.loads((src / "run.json").read_text())
    last = run["max_iters"] - 1
    model = src / f"model_{last}.pt"
    log = src / "inference.log"
    events = sorted(src.glob("events.out.tfevents.*"))
    if run["exp_name"] != name or run["elapsed_seconds"] is None:
        raise ValueError("Проверьте имя и завершение опыта в run.json")
    if not training_only and model.name not in log.read_text().splitlines()[0]:
        raise ValueError("Инференс выполнен с другим чекпоинтом")
    with zipfile.ZipFile(model) as archive:
        if archive.testzip() is not None:
            raise ValueError("Повреждён чекпоинт")
    curve, sessions = training_history(events)
    if not curve or max(curve) != last:
        raise ValueError("Нет финального mean_reward в TensorBoard")
    rows = [] if training_only else episodes(log)
    dst = RESULTS / name
    dst.mkdir(parents=True, exist_ok=True)
    for path in [src / "config.json", src / "run.json", *events]:
        shutil.copyfile(path, dst / path.name)
    shutil.copyfile(model, dst / "final.pt")
    if rows:
        shutil.copyfile(log, dst / log.name)
        write_csv(dst / "episodes.csv", ["episode", "reward", "grasp", "success", "distance_mm"], rows)
    if run["resume"]:
        write_csv(dst / "sessions.csv", ["event_file", "first_step", "last_step",
                                        "wall_seconds", "compute_seconds"], sessions)
    write_csv(dst / "curve.csv", ["iteration", "mean_reward"], curve.items())
    print(name, "mean_reward:", curve[last], "последние 50:", mean(list(curve.values())[-50:]))


def settings(run):
    lines = [f'EXP_NAME = "{run["exp_name"]}"', f'NUM_ENVS = {run["num_envs"]}',
             f'MAX_ITERS = {run["max_iters"]}']
    for key, value in run["change"].items():
        if key not in ("num_envs", "max_iters"):
            target = ('cfg_dict["algorithm"]["learning_rate"]' if key == "learning_rate"
                      else f"env_cfg.reward_config.scales.{key}")
            lines.append(f"{target} = {value}")
    return "\n".join(lines)


def report(name, observation):
    table = RESULTS / "experiments.csv"
    notes = {}
    if table.exists():
        with table.open() as file:
            notes = {row["experiment"]: row["behavior"] for row in csv.DictReader(file)}
    notes[name] = observation
    FIGURES.mkdir(exist_ok=True)
    colors = ["#086e75", "#ca560d", "#5543a3", "#ac3064", "#39732a"]
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    fig2, dist = plt.subplots(figsize=(10, 4.5), layout="constrained")
    summary = []
    for index, (exp, note) in enumerate(notes.items()):
        folder = RESULTS / exp
        run = json.loads((folder / "run.json").read_text())
        log = folder / "inference.log"
        rows = episodes(log) if log.exists() else []
        with (folder / "curve.csv").open() as file:
            x, y = zip(*[(int(r["iteration"]), float(r["mean_reward"])) for r in csv.DictReader(file)])
        n = sum(r[3] for r in rows)
        distances = [r[4] for r in rows]
        if exp == "baseline":
            base_reward, base_n = y[-1], n
        seconds = run["elapsed_seconds"]
        if run["resume"]:
            with (folder / "sessions.csv").open() as file:
                seconds = sum(float(r["wall_seconds"]) for r in csv.DictReader(file))
        summary.append([exp, settings(run), "", round(y[-1], 2), f"{n}/10" if rows else "",
                        round(y[-1]-base_reward, 2), (n-base_n)*10 if rows else "",
                        round(seconds, 1),
                        sum(r[2] for r in rows) if rows else "",
                        round(mean(distances), 1) if rows else "", note])
        color = colors[index % len(colors)]
        ax.plot(x, y, color=color, alpha=.24, lw=1)
        ax.plot(x[24:], [mean(y[i-24:i+1]) for i in range(24, len(y))],
                color=color, lw=2.2, label=exp)
        if rows:
            # Смещение позволяет видеть совпадающие расстояния.
            offset = (index - (len(notes) - 1) / 2) * 0.14
            dist.scatter([i + offset for i in range(1, 11)], distances, color=color, s=60, label=exp)
    dist.axhline(50, ls="--", color="#b04424", label="Порог успеха (50 мм)")
    dist.set_xticks(range(1, 11))
    upper = dist.get_ylim()[1]
    if upper > 150:
        # Сохраняем линейную шкалу вокруг порога, не обрезая крупные промахи.
        dist.set_yscale("symlog", linthresh=80, linscale=1.6)
        ticks = [0, 10, 20, 30, 40, 50, 60, 70, 80, 150, 300, 600, 1200]
        ticks = [t for t in ticks if t <= upper]
        dist.set_yticks(ticks, labels=ticks)
        labeled = set()
        for series in dist.collections:
            for episode, distance in series.get_offsets():
                if distance > 150 and distance == max(series.get_offsets()[:, 1]):
                    if (round(episode), distance) in labeled:
                        continue
                    labeled.add((round(episode), distance))
                    dist.annotate(f"{distance:.0f} мм", (episode, distance),
                                  xytext=(0, 9 if distance > 500 else -15),
                                  textcoords="offset points", ha="center")
        upper *= 1.65
    dist.set_ylim(bottom=0, top=max(65, upper))
    for axis, title, xlabel, ylabel, filename in [
        (ax, "Награда в ходе обучения", "Итерация", "Средняя награда", "learning_curves"),
        (dist, "Расстояние от куба до цели в конце эпизода", "Эпизод", "Расстояние, мм", "metrics_comparison")]:
        axis.set(xlabel=xlabel, ylabel=ylabel)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.2)
        axis.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
        axis.figure.suptitle(title, x=0.07, ha="left", fontweight="bold", fontsize=15)
        axis.figure.savefig(FIGURES / f"{filename}.png", dpi=150)
    write_csv(table, ["experiment", "settings", "training_command", "mean_reward", "SR",
                      "delta_reward", "delta_SR_pp", "training_seconds", "grasps",
                      "mean_distance_mm", "behavior"], summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("observation", nargs="?")
    parser.add_argument("--training-only", action="store_true", help="Добавить обучение до оценки модели")
    args = parser.parse_args()
    if args.experiment != "baseline" and not (RESULTS / "experiments.csv").exists():
        parser.error("Сначала соберите baseline")
    if args.training_only:
        if args.experiment == "baseline" or (RESULTS / args.experiment / "inference.log").exists():
            parser.error("Для baseline и уже оценённых моделей нужен полный отчёт")
    elif not args.observation:
        parser.error("Добавьте наблюдение по видео или выберите --training-only")
    collect(args.experiment, args.training_only)
    report(args.experiment, args.observation)
