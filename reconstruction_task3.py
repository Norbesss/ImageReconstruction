"""3. feladat: teljes kombinációs szögkeresés a task2 DART rekonstrukciójával.

Példák:
    python reconstruction_task3.py --angle-step 20
    python reconstruction_task3.py --angle-step 15 --projection-counts 2 3 4
    python reconstruction_task3.py --angle-step 1 --projection-counts 2 --dry-run
    python reconstruction_task3.py --output-dir results_task3/exhaustive_step_20 --resume
    python reconstruction_task3.py --export-tables-from results_task3/exhaustive_step_20
    python reconstruction_task3.py --export-overviews-from results_task3/exhaustive_step_20
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from itertools import combinations
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import skimage
from skimage import io

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import reconstruction_task2 as task2
from reconstruction_task2 import (
    INPUT_FILE, IMAGE_SIZE, GOOD_RME, OUTPUT_DIR as TASK2_OUTPUT_DIR,
    load_binary_image, projection_matrix, dart, relative_mean_error,
)


HISTORY_FIELDS = ("projection_count", "combination_index", "angles", "is_equiangular",
                  "rme", "projection_seconds", "dart_seconds", "evaluation_seconds",
                  "cumulative_search_seconds", "status")
SUMMARY_FIELDS = ("projection_count", "candidate_count", "expected_combinations",
                  "evaluated_combinations", "non_equiangular_combinations", "search_seconds",
                  "best_unrestricted_angles", "best_unrestricted_rme",
                  "best_non_equiangular_angles", "best_non_equiangular_rme", "status")
COMPARISON_FIELDS = ("method", "projection_count", "angles", "rme", "is_equiangular",
                     "meets_threshold", "projection_seconds", "dart_seconds",
                     "evaluation_seconds", "search_seconds", "status",
                     "delta_same_count_rme", "delta_reference_rme")
RME_RUNTIME_FIELDS = ("projection_count", "rme_percent", "runtime_seconds")
RME_RUNTIME_PLOT_MAX_COUNT = 40
FOCUSED_RME_COUNTS = (2, 3, 4)
RME_COMPARISON_COUNTS = tuple(range(2, 9))


def validate_angles(angles):
    values = np.asarray(list(angles), dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("A szöghalmaz nem üres, egydimenziós és véges legyen.")
    values.sort()
    if np.any(values < 0) or np.any(values >= 180) or np.any(np.diff(values) <= 1e-8):
        raise ValueError("A szögek legyenek különbözők és a [0, 180) tartományban.")
    return tuple(float(value) for value in values)


def is_equiangular(angles):
    angles = validate_angles(angles)
    if len(angles) < 2:
        return True
    gaps = np.diff(np.r_[angles, angles[0] + 180.0])
    return bool(np.allclose(gaps, 180.0 / len(angles), rtol=0, atol=1e-8))


def cyclic_gaps(angles):
    angles = validate_angles(angles)
    return tuple(float(x) for x in np.diff(np.r_[angles, angles[0] + 180.0]))


def evaluate_angles(original, angles):
    angles = validate_angles(angles)
    if original.shape != (IMAGE_SIZE, IMAGE_SIZE) or original.dtype != np.bool_:
        raise ValueError("A task2 256×256-os bináris bemenete szükséges.")
    start = perf_counter()
    matrix, _ = projection_matrix(original.shape[0], np.asarray(angles))
    sinogram = matrix @ original.ravel().astype(np.float32)
    projected = perf_counter()
    reconstruction = dart(matrix, sinogram, original.shape[0])
    reconstructed = perf_counter()
    rme = relative_mean_error(original, reconstruction)
    if not math.isfinite(rme):
        raise ValueError("A DART érvénytelen RME-t adott.")
    return dict(angles=angles, rme=float(rme), reconstruction=reconstruction,
                projection_seconds=projected-start, dart_seconds=reconstructed-projected,
                evaluation_seconds=perf_counter()-start)


def angle_json(angles):
    return json.dumps(list(angles), ensure_ascii=False, separators=(",", ":"))


def _slim(result):
    return {key: value for key, value in result.items() if key != "reconstruction"}


def _better(candidate, incumbent):
    return incumbent is None or (candidate["rme"], candidate["angles"]) < (incumbent["rme"], incumbent["angles"])


def exhaustive_search(evaluate, candidates, p, log_candidate=None, prior_rows=(), progress=None):
    """Streamelt teljes bejárás. A prior_rows csak ellenőrzött kombinációs prefix lehet."""
    candidates = validate_angles(candidates)
    if not isinstance(p, int) or not 1 <= p <= len(candidates):
        raise ValueError("Érvénytelen vetületszám.")
    expected = math.comb(len(candidates), p)
    prior_rows = list(prior_rows)
    if len(prior_rows) > expected:
        raise ValueError("A checkpointban túl sok kombináció van.")
    best_all = best_non = None
    non_count = 0
    for index, angles in enumerate(combinations(candidates, p), 1):
        if index <= len(prior_rows):
            row = prior_rows[index-1]
            if (int(row["combination_index"]) != index or
                    tuple(json.loads(row["angles"])) != angles or row["status"] != "complete"):
                raise ValueError("A checkpoint nem a kombinációs sorrend egyedi prefixe.")
            result = dict(angles=angles, rme=float(row["rme"]),
                          projection_seconds=float(row["projection_seconds"]),
                          dart_seconds=float(row["dart_seconds"]),
                          evaluation_seconds=float(row["evaluation_seconds"]))
            equi = is_equiangular(angles)
            if str(row["is_equiangular"]).lower() != str(equi).lower():
                raise ValueError("A checkpoint szögosztályozása eltér.")
        else:
            result = _slim(evaluate(angles))
            result["angles"] = angles
            equi = is_equiangular(angles)
            if not math.isfinite(result["rme"]):
                raise ValueError("Érvénytelen RME.")
            if log_candidate:
                log_candidate(index, angles, equi, result)
        if not equi:
            non_count += 1
        if _better(result, best_all):
            best_all = result
        if not equi and _better(result, best_non):
            best_non = result
        if progress and index > len(prior_rows):
            progress(index, expected, best_all["rme"])
    return dict(projection_count=p, expected_combinations=expected,
                evaluated_combinations=expected, non_equiangular_combinations=non_count,
                best_unrestricted=best_all, best_non_equiangular=best_non, status="complete")


def read_reference(path):
    if not path.exists():
        return None, None, {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    values = {int(row["projection_count"]): float(row["rme"]) for row in rows}
    if not values or any(not math.isfinite(value) for value in values.values()):
        raise ValueError("Érvénytelen referencia CSV.")
    ordered = sorted(values)
    eligible = [p for p in ordered if all(values[q] <= GOOD_RME for q in ordered if q >= p)]
    p_ref = min(eligible) if eligible else None
    return p_ref, values.get(p_ref), values


def save_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def plot_rme_runtime_table(path, rows, method):
    """Kétpaneles ábra a táblázat tényleges, legfeljebb 40 vetületes soraiból."""
    selected = [row for row in rows
                if int(row["projection_count"]) <= RME_RUNTIME_PLOT_MAX_COUNT]
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    title = "Egyenletes kontroll" if method == "uniform" else "Nem-ekvianguláris optimum"
    time_label = ("Egy rekonstrukció teljes ideje"
                  if method == "uniform" else "Teljes kimerítő keresési idő")
    fig.suptitle(f"{title} — legfeljebb {RME_RUNTIME_PLOT_MAX_COUNT} vetület")
    if selected:
        positions = np.arange(len(selected))
        rmes = [float(row["rme_percent"]) for row in selected]
        runtimes = [float(row["runtime_seconds"]) for row in selected]
        axes[0].plot(positions, rmes, "o", color="tab:blue")
        if all(rme > 0 for rme in rmes):
            axes[0].set_yscale("log")
        axes[1].plot(positions, runtimes, "s", color="tab:orange")
        axes[1].set_xticks(positions, [row["projection_count"] for row in selected])
    else:
        for axis in axes:
            axis.text(.5, .5, "Nincs alkalmazható, mért adat 40 vetületig",
                      ha="center", va="center", transform=axis.transAxes)
    axes[0].set_ylabel("RME (%)")
    axes[1].set(xlabel="Vetületszám (mért értékek)", ylabel="Futásidő (s)", title=time_label)
    for axis in axes:
        axis.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_rme_two_to_four(path, rows, method):
    """Külön RME-grafikon a 2–4 vetületes tényleges mérésekből."""
    selected = [row for row in rows
                if int(row["projection_count"]) in FOCUSED_RME_COUNTS]
    if not selected:
        return False
    counts = [int(row["projection_count"]) for row in selected]
    errors = [float(row["rme_percent"]) for row in selected]
    title = "Egyenletes vetületek" if method == "uniform" else "Nem-ekvianguláris vetületek"
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(counts, errors, "o", color="tab:blue" if method == "uniform" else "tab:orange",
              markersize=8)
    axis.set(title=f"{title} — RME, 2–4 vetület", xlabel="Vetületszám", ylabel="RME (%)",
             xlim=(1.75, 4.25), xticks=FOCUSED_RME_COUNTS)
    axis.set_ylim(bottom=0)
    axis.grid(alpha=.3)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def plot_rme_comparison_two_to_eight(path, comparisons):
    """Két mért RME-sorozat közös, pontokat összekötő 2–8-as grafikonja."""
    series = []
    for method, label, color in (
        ("uniform", "Egyenletes kontroll", "tab:blue"),
        ("exhaustive_non_equiangular", "Nem-ekvianguláris optimum", "tab:orange"),
    ):
        values = {int(row["projection_count"]): 100 * float(row["rme"])
                  for row in comparisons
                  if row["method"] == method and row["status"] == "complete"
                  and int(row["projection_count"]) in RME_COMPARISON_COUNTS}
        if any(count not in values for count in RME_COMPARISON_COUNTS):
            return False  # Hiányzó vetületszámhoz nem rajzolunk becsült pontot.
        series.append((label, color, [values[count] for count in RME_COMPARISON_COUNTS]))
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for label, color, errors in series:
        axis.plot(RME_COMPARISON_COUNTS, errors, marker="o", linewidth=2,
                  markersize=6, color=color, label=label)
    if all(error > 0 for _, _, errors in series for error in errors):
        axis.set_yscale("log")
        ylabel = "RME (%) — logaritmikus skála"
    else:
        ylabel = "RME (%)"
    axis.set(title="Mért RME 2–8 vetületből", xlabel="Vetületszám", ylabel=ylabel,
             xticks=RME_COMPARISON_COUNTS, xlim=(1.8, 8.2))
    axis.grid(alpha=.3, which="both")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def plot_rme_series_two_to_eight(path, comparisons, method):
    """Egy módszer hét mért RME-pontjának vonaldiagramja."""
    values = {int(row["projection_count"]): 100 * float(row["rme"])
              for row in comparisons
              if row["method"] == method and row["status"] == "complete"
              and int(row["projection_count"]) in RME_COMPARISON_COUNTS}
    if any(count not in values for count in RME_COMPARISON_COUNTS):
        return False
    title = "Egyenletes vetületek" if method == "uniform" else "Nem-ekvianguláris vetületek"
    color = "tab:blue" if method == "uniform" else "tab:orange"
    errors = [values[count] for count in RME_COMPARISON_COUNTS]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(RME_COMPARISON_COUNTS, errors, marker="o", linewidth=2, color=color)
    if all(error > 0 for error in errors):
        axis.set_yscale("log")
        ylabel = "RME (%) — logaritmikus skála"
    else:
        ylabel = "RME (%)"
    axis.set(title=f"{title} — RME, 2–8 vetület", xlabel="Vetületszám", ylabel=ylabel,
             xticks=RME_COMPARISON_COUNTS, xlim=(1.8, 8.2))
    axis.grid(alpha=.3, which="both")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def format_rme_runtime_table_rows(rows, method, projection_counts):
    """A ténylegesen keresett vetületszámok formázott táblázatsorai."""
    by_count = {int(row["projection_count"]): row for row in rows}
    counts = tuple(int(count) for count in projection_counts)
    if not counts or len(set(counts)) != len(counts) or any(count < 1 for count in counts):
        raise ValueError("A táblázat vetületszámai legyenek egyedi pozitív egészek.")
    cells = []
    for count in sorted(counts):
        if count in by_count:
            row = by_count[count]
            cells.append([str(count), f"{float(row['rme_percent']):.4f}",
                          f"{float(row['runtime_seconds']):.3f}"])
        elif method == "exhaustive_non_equiangular" and count == 1:
            cells.append(["1", "nem értelmezhető", "—"])
        else:
            raise ValueError(f"Hiányzik a mért eredmény a táblázatból: {method}, p={count}.")
    return cells


def plot_rme_runtime_table_image(path, rows, method, projection_counts):
    """A keresett vetületszámokat követő háromoszlopos táblázatkép."""
    cells = format_rme_runtime_table_rows(rows, method, projection_counts)
    title = "Egyenletes vetületek" if method == "uniform" else "Nem-ekvianguláris vetületek"
    time_note = ("Futásidő: egy rekonstrukció teljes kiértékelése"
                 if method == "uniform" else "Futásidő: az összes kombináció teljes keresése")
    figure_height = max(3.5, 1.3 + .65 * (len(cells) + 1))
    figure, axis = plt.subplots(figsize=(8, figure_height))
    axis.axis("off")
    table = axis.table(cellText=cells,
                       colLabels=("Vetületszám", "RME (%)", "Futásidő (s)"),
                       cellLoc="center", colLoc="center", bbox=(.02, .10, .96, .78))
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row_index, _), cell in table.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        if row_index == 0:
            cell.set_facecolor("#dbeafe")
            cell.set_text_props(weight="bold")
        elif row_index % 2 == 0:
            cell.set_facecolor("#f8fafc")
    figure.suptitle(f"{title} — mért vetületszámok", fontsize=15)
    figure.text(.5, .04, time_note, ha="center", fontsize=10)
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def write_rme_runtime_tables(out, comparisons, projection_counts):
    """Háromoszlopos táblák és hozzájuk tartozó ábrák mért adatokból.

    Uniform: egyetlen teljes kiértékelés ideje. Non-equi: az adott p teljes
    kimerítő keresési ideje. A nem értelmezhető p=1 nem kerül a non-equi CSV-be;
    a képként mentett táblázatban külön jelölést kap.
    """
    specifications = (
        ("uniform", "uniform_rme_runtime.csv", "evaluation_seconds"),
        ("exhaustive_non_equiangular", "non_equi_rme_runtime.csv", "search_seconds"),
    )
    written = []
    for method, filename, runtime_key in specifications:
        rows = []
        seen_counts = set()
        for result in comparisons:
            if result["method"] != method or result["status"] != "complete":
                continue
            count = int(result["projection_count"])
            rme = float(result["rme"])
            runtime = float(result[runtime_key])
            if count < 1 or count in seen_counts or not math.isfinite(rme) or rme < 0 or not math.isfinite(runtime) or runtime < 0:
                raise ValueError(f"Érvénytelen vagy ismételt mérés: {method}, p={count}.")
            seen_counts.add(count)
            rows.append(dict(projection_count=str(count), rme_percent=str(100*rme),
                             runtime_seconds=str(runtime)))
        if not rows and method == "uniform":
            raise ValueError(f"Nincs teljes mérés a {method} táblához.")
        rows.sort(key=lambda row: int(row["projection_count"]))
        path = out / filename
        if path.exists():
            with path.open(newline="", encoding="utf-8") as file:
                existing = csv.DictReader(file)
                if tuple(existing.fieldnames or ()) != RME_RUNTIME_FIELDS or list(existing) != rows:
                    raise FileExistsError(f"A meglévő táblázat eltér; nem írjuk felül: {path}")
        else:
            save_csv(path, RME_RUNTIME_FIELDS, rows)
        written.append(path)
        figure_path = out / filename.replace(".csv", "_upto_40.png")
        plot_rme_runtime_table(figure_path, rows, method)
        written.append(figure_path)
        rme_figure_path = out / filename.replace("_rme_runtime.csv", "_rme_002_004.png")
        if plot_rme_two_to_four(rme_figure_path, rows, method):
            written.append(rme_figure_path)
        table_figure_path = out / filename.replace("_rme_runtime.csv", "_rme_runtime_table.png")
        plot_rme_runtime_table_image(table_figure_path, rows, method, projection_counts)
        written.append(table_figure_path)
    comparison_figure_path = out / "rme_comparison_002_008.png"
    if plot_rme_comparison_two_to_eight(comparison_figure_path, comparisons):
        written.append(comparison_figure_path)
    for method, filename in (("uniform", "uniform_rme_002_008.png"),
                             ("exhaustive_non_equiangular", "non_equi_rme_002_008.png")):
        path = out / filename
        if plot_rme_series_two_to_eight(path, comparisons, method):
            written.append(path)
    return written


def export_tables_from_completed_run(out):
    """Már mért adatok exportja új DART-futtatás és időmérés nélkül."""
    out = out.resolve()
    config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    if config["status"] != "complete":
        raise ValueError("Csak teljes mérésből lehet végleges táblázatot készíteni.")
    with (out / "comparison.csv").open(newline="", encoding="utf-8") as file:
        comparisons = list(csv.DictReader(file))
    return write_rme_runtime_tables(out, comparisons, config["projection_counts"])


def save_image(path, image):
    io.imsave(path, image.astype(np.uint8)*255, check_contrast=False)


def save_pair(folder, label, original, reconstruction):
    folder.mkdir(exist_ok=True)
    save_image(folder / f"{label}.png", reconstruction)
    difference = folder.parent / "difference_images"
    difference.mkdir(exist_ok=True)
    save_image(difference / f"{label}.png", original != reconstruction)


FOCUSED_OVERVIEWS = (
    ("non_equi", "overview_non_equi_002_004.png"),
    ("uniform", "overview_uniform_002_004.png"),
)


def save_focused_overviews(out, original, images, require_all=False):
    """Négy panel: eredeti kép, majd a 2/3/4 vetületes rekonstrukciók."""
    required = {f"{prefix}_{count:03d}" for prefix, _ in FOCUSED_OVERVIEWS
                for count in (2, 3, 4)}
    missing = sorted(required - images.keys())
    if require_all and missing:
        raise FileNotFoundError("Hiányzó rekonstrukciók: " + ", ".join(missing))
    paths = []
    for prefix, filename in FOCUSED_OVERVIEWS:
        labels = [f"{prefix}_{count:03d}" for count in (2, 3, 4)]
        if any(label not in images for label in labels):
            continue  # Egyedi vetületszámú futásnál nincs teljes négyes kép.
        selected = [("Eredeti", original), *[(label, images[label]) for label in labels]]
        if any(image.shape != (IMAGE_SIZE, IMAGE_SIZE) for _, image in selected):
            raise ValueError("Az áttekintő kép bemenetei nem 256×256-osak.")
        figure, axes = plt.subplots(1, 4, figsize=(12, 3.5))
        for axis, (label, image) in zip(axes, selected):
            axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axis.set_title(label)
            axis.axis("off")
        figure.tight_layout()
        path = out / filename
        figure.savefig(path, dpi=160)
        plt.close(figure)
        paths.append(path)
    return paths


def export_overviews_from_completed_run(out):
    """Mentett bináris képekből rajzol, új DART-rekonstrukció nélkül."""
    out = out.resolve()
    config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    if config["status"] != "complete":
        raise ValueError("Csak teljes mérésből lehet végleges áttekintő képeket készíteni.")
    paths = {"Eredeti": out / "original_binary.png"}
    paths.update({f"{prefix}_{count:03d}": out / "reconstructions" / f"{prefix}_{count:03d}.png"
                  for prefix, _ in FOCUSED_OVERVIEWS for count in (2, 3, 4)})
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Hiányzó mentett képek: " + ", ".join(missing))
    images = {}
    for label, path in paths.items():
        image = io.imread(path)
        if image.shape != (IMAGE_SIZE, IMAGE_SIZE) or not np.isin(image, (0, 255)).all():
            raise ValueError(f"Érvénytelen bináris kép: {path}")
        images[label] = image.astype(bool)
    return save_focused_overviews(out, images.pop("Eredeti"), images, require_all=True)


def _plot_results(out, summaries, comparisons, original, images):
    complete = [s for s in summaries if s["status"] == "complete"]
    controls = sorted((r for r in comparisons if r["method"] == "uniform" and r["status"] == "complete"),
                      key=lambda r: r["projection_count"])
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([r["projection_count"] for r in controls], [100*r["rme"] for r in controls],
            "o-", label="Egyenletes DART-kontroll")
    for method, label, marker in (("exhaustive_non_equiangular", "Nem-ekvianguláris optimum", "s"),
                                  ("exhaustive_unrestricted", "Szabad optimum", "^")):
        points = sorted((r for r in comparisons if r["method"] == method and r["status"] == "complete"),
                        key=lambda r: r["projection_count"])
        if points:
            ax.plot([r["projection_count"] for r in points], [100*r["rme"] for r in points],
                    marker+"-", label=label)
    ax.set(xlabel="Vetületszám", ylabel="RME (%)", title="Mért rekonstrukciós hiba")
    ax.set_xticks(sorted({r["projection_count"] for r in controls}))
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "rme_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ps = [s["projection_count"] for s in complete]
    ax.bar(np.asarray(ps)-.18, [s["search_seconds"] for s in complete], width=.36,
           label="Teljes keresés")
    single = {r["projection_count"]: r["evaluation_seconds"] for r in comparisons
              if r["method"] == "exhaustive_non_equiangular" and r["status"] == "complete"}
    ax.bar(np.asarray([p for p in ps if p in single])+.18,
           [single[p] for p in ps if p in single], width=.36,
           label="Nyertes egyszeri kiértékelése")
    ax.set(xlabel="Vetületszám", ylabel="Másodperc", title="Mért futási idők")
    ax.set_xticks(ps); ax.legend(); ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(out / "runtime_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(np.asarray(ps)-.18, [s["expected_combinations"] for s in complete], width=.36,
           label="Elvárt")
    ax.bar(np.asarray(ps)+.18, [s["evaluated_combinations"] for s in complete], width=.36,
           label="Kiértékelt")
    ax.set(xlabel="Vetületszám", ylabel="Kombinációk", title="A teljes bejárás ellenőrzése")
    ax.set_xticks(ps); ax.legend(); fig.tight_layout()
    fig.savefig(out / "combination_counts.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(max(1, len(complete)), 1, figsize=(9, max(2.5, len(complete)*2.5)), squeeze=False)
    for ax, summary in zip(axes.flat, complete):
        value = summary["best_non_equiangular_angles"]
        if value:
            angles = json.loads(value)
            ax.scatter(angles, [0]*len(angles), s=100)
            ax.set_title(f'p={summary["projection_count"]}: {angles}°; ciklikus rések: {list(cyclic_gaps(angles))}°')
        else:
            ax.set_title(f'p={summary["projection_count"]}: nincs nem-ekvianguláris halmaz')
        ax.set(xlim=(0, 180), ylim=(-.5, .5), yticks=[], xlabel="Irány (fok)")
        ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); fig.savefig(out / "angle_comparison.png", dpi=160); plt.close(fig)

    selected = [("Eredeti", original)]
    for key in sorted(images):
        if key.startswith("uniform_") or key.startswith("non_equi_"):
            selected.append((key, images[key]))
    cols = 4; rows = math.ceil(len(selected)/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3*rows), squeeze=False)
    for ax in axes.flat: ax.axis("off")
    for ax, (label, image) in zip(axes.flat, selected):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1); ax.set_title(label)
    fig.tight_layout(); fig.savefig(out / "overview.png", dpi=160); plt.close(fig)


def _write_analysis(out, config, summaries, comparisons, wall_seconds):
    reference = config["reference"]
    p_ref, rme_ref = reference["projection_count"], reference["rme"]
    lines = ["# 3. feladat – teljes kombinációs szögkeresés", "",
             f"Bemenet: `{INPUT_FILE.name}`; SHA-256: `{config['input_sha256']}`.",
             f"Jelöltrács: {config['candidates']} fok; a vizsgált vetületszámok: {config['projection_counts']}.",
             f"Referencia: p_ref={p_ref}, RME={rme_ref}; forrás: `{reference['file']}`.",
             "A task2 küszöbe RME ≤ 0,01; az RME az eltérő pixelek és a fehér referenciapixelek hányadosa.",
             "A DART a task2 változatlan vetítőjét, SIRT-jét, paramétereit és 42-es seedjét használja.",
             "Az eredeti kép csak a szimulált vetületek és a kiértékelési RME számításához kell.", "",
             "| p | Vizsgált / elvárt | Szabad optimum (szögek; RME) | Nem-ekvianguláris szögek | Ciklikus rések | RME | Egyenletes kontroll RME | Keresés (s) | Egyszeri DART (s) |",
             "|---:|---:|---|---|---|---:|---:|---:|---:|"]
    for summary in summaries:
        p = summary["projection_count"]
        non = next((r for r in comparisons if r["projection_count"] == p and r["method"] == "exhaustive_non_equiangular"), None)
        uniform = next((r for r in comparisons if r["projection_count"] == p and r["method"] == "uniform"), None)
        angles = json.loads(non["angles"]) if non and non["status"] == "complete" else None
        lines.append(f"| {p} | {summary['evaluated_combinations']} / {summary['expected_combinations']} | "
                     f"{json.loads(summary['best_unrestricted_angles'])}; {summary['best_unrestricted_rme']:.8f} | "
                     f"{angles if angles is not None else 'nem értelmezhető'} | "
                     f"{list(cyclic_gaps(angles)) if angles is not None else '—'} | "
                     f"{non['rme'] if angles is not None else '—'} | "
                     f"{uniform['rme'] if uniform else '—'} | {summary['search_seconds']:.6f} | "
                     f"{non['dart_seconds'] if angles is not None else '—'} |")
    lines += ["", "A teljes keresési idő a kombinációk bejárásának fali ideje; a nyertes egyszeri DART-ideje egyetlen jelölté.",
              f"A program mért teljes fali ideje: {wall_seconds:.6f} s.", ""]
    if p_ref is not None:
        for summary in summaries:
            p = summary["projection_count"]
            non = next((r for r in comparisons if r["projection_count"] == p and r["method"] == "exhaustive_non_equiangular"), None)
            uniform = next((r for r in comparisons if r["projection_count"] == p and r["method"] == "uniform"), None)
            if non and non["status"] == "complete":
                delta = non["rme"] - rme_ref
                same = non["rme"] - uniform["rme"]
                lines.append(f"- p={p}: nem-ekvianguláris RME {non['rme']:.8f}; azonos p-jű kontrollhoz képest "
                             f"{same:+.8f}, a task2 referenciához képest {delta:+.8f} "
                             f"({100*delta:+.4f} százalékpont). Vetületszám-változás: {100*(p_ref-p)/p_ref:.1f}%. "
                             f"Küszöb: {'teljesül' if non['rme'] <= GOOD_RME else 'nem teljesül'}.")
        lines += ["", "A küszöb elérése önmagában nem bizonyítja, hogy az előnyt a szögoptimalizálás okozta: az azonos p-jű egyenletes kontrollt is össze kell vetni."]
    lines += ["", "Az optimum kizárólag ezen a véges jelöltrácson, adott képpel és task2-beállításokkal értendő.",
              "A `candidate_history.csv` minden tényleges jelöltet és idejét tartalmazza; a tesztek szintetikus értékei nem szerepelnek itt.",
              "A `uniform_rme_runtime.csv` futásideje egyetlen vetületképzés és DART-kiértékelés ideje; a `non_equi_rme_runtime.csv` futásideje az adott p teljes kimerítő keresési ideje. Az RME mindkét fájlban százalékban szerepel.",
              "A `uniform_rme_002_004.png` és `non_equi_rme_002_004.png` külön mutatja a 2–4 vetületes RME-méréseket.",
              "A `rme_comparison_002_008.png`, `uniform_rme_002_008.png` és `non_equi_rme_002_008.png` a 2–8 vetületes mért RME-pontokat vonallal összekötve ábrázolja, ha mind a hét vetületszám rendelkezésre áll.",
              "A `uniform_rme_runtime_table.png` és `non_equi_rme_runtime_table.png` a futásban keresett vetületszámok RME-jét és futásidejét mutatja táblázatképben; egy nem-ekvianguláris vetület nem értelmezhető.",
              "Az `overview_non_equi_002_004.png` és `overview_uniform_002_004.png` külön négy panelen mutatja az eredeti képet és a 2–4 vetületes rekonstrukciókat, ha mindegyik rendelkezésre áll.",
              "", "Reprodukció: `python reconstruction_task3.py --angle-step 20`; tesztek: `python -m unittest discover -s tests -v`. "]
    (out / "analysis.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    outline = ["# 10–15 perces bemutatóvázlat", "", "1. Feladat és task2 referencia (1 perc).",
               "2. Egyenletes és nem-ekvianguláris szögek, ciklikus rések (2 perc).",
               "3. Kimerítő keresés: `C(m,p)`, teljes bejárás és döntetlenkezelés (2 perc).",
               "4. Task2 vetítő, SIRT és DART változatlan újrafelhasználása (2 perc).",
               "5. Mérési konfiguráció, eredményképek, RME és kontroll (3 perc).",
               "6. Keresési és egyszeri rekonstrukciós idők, következtetés (2 perc).", "",
               "Az adatok és ábrák az `analysis.md` és CSV fájlokban vannak; ez vázlat, nem PDF."]
    (out / "presentation_outline.md").write_text("\n".join(outline)+"\n", encoding="utf-8")


def run(args):
    wall_start = perf_counter()
    p_ref, rme_ref, _ = read_reference(args.reference_file)
    candidates = validate_angles(args.candidates if args.candidates else np.arange(0, 180, args.angle_step))
    counts = tuple(args.projection_counts or range(1, min((p_ref-1 if p_ref else len(candidates)), len(candidates))+1))
    if not counts or len(set(counts)) != len(counts) or any(p < 1 or p > len(candidates) for p in counts):
        raise ValueError("A vetületszámok legyenek egyediek és 1..jelöltszám közöttiek.")
    counts = tuple(sorted(counts))
    for p in counts:
        print(f"p={p}: C({len(candidates)},{p})={math.comb(len(candidates),p)}", flush=True)
    if args.dry_run:
        print("Tervező mód: rekonstrukció és mérés nem történt.")
        return
    out = args.output_dir or Path("results_task3") / (f"exhaustive_step_{args.angle_step}" if not args.candidates else "exhaustive_custom")
    out = out.resolve()
    if out.exists() and not args.resume:
        raise FileExistsError(f"A meglévő eredményeket nem írjuk felül: {out}. Folytatáshoz --resume.")
    out.mkdir(parents=True, exist_ok=True)
    image_hash = hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest()
    source_hash = hashlib.sha256(Path(__file__).read_bytes()+Path(task2.__file__).read_bytes()).hexdigest()
    config = dict(input_sha256=image_hash, code_sha256=source_hash, candidates=candidates,
                  projection_counts=counts, reference=dict(file=str(args.reference_file),
                  projection_count=p_ref, rme=rme_ref), seed=task2.RANDOM_SEED,
                  dart_parameters=dict(initial_sirt_steps=task2.INITIAL_SIRT_STEPS,
                  dart_iterations=task2.DART_ITERATIONS, inner_sirt_steps=task2.INNER_SIRT_STEPS,
                  random_free_probability=task2.RANDOM_FREE_PROBABILITY,
                  smoothing_sigma=task2.SMOOTHING_SIGMA), platform=platform.platform(),
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                  skimage=skimage.__version__, matplotlib=matplotlib.__version__), status="partial")
    config_path = out / "run_config.json"
    if args.resume and config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("input_sha256", "code_sha256", "candidates", "projection_counts", "reference", "seed", "dart_parameters"):
            if json.dumps(previous[key], sort_keys=True) != json.dumps(config[key], sort_keys=True):
                raise ValueError(f"A folytatás konfigurációja eltér: {key}")
    elif args.resume and any(out.iterdir()):
        raise ValueError("Nem található folytatható run_config.json.")
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    start = perf_counter(); original = load_binary_image(INPUT_FILE); preprocess_seconds = perf_counter()-start
    config["preprocess_seconds"] = preprocess_seconds
    save_image(out / "original_binary.png", original)
    history_path = out / "candidate_history.csv"
    if not history_path.exists():
        save_csv(history_path, HISTORY_FIELDS, [])
    with history_path.open(newline="", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    if len({(int(r["projection_count"]), int(r["combination_index"])) for r in history}) != len(history):
        raise ValueError("Duplikált kombináció a naplóban.")
    if any(int(r["projection_count"]) not in counts for r in history):
        raise ValueError("A naplóban idegen vetületszám van.")
    summaries, comparisons, images = [], [], {}
    try:
        for p in counts:
            prior = [row for row in history if int(row["projection_count"]) == p]
            previous_seconds = float(prior[-1]["cumulative_search_seconds"]) if prior else 0.0
            search_start = perf_counter()
            with history_path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
                def log_candidate(index, angles, equi, result):
                    writer.writerow(dict(projection_count=p, combination_index=index,
                                         angles=angle_json(angles), is_equiangular=equi,
                                         rme=result["rme"], projection_seconds=result["projection_seconds"],
                                         dart_seconds=result["dart_seconds"],
                                         evaluation_seconds=result["evaluation_seconds"],
                                         cumulative_search_seconds=previous_seconds+perf_counter()-search_start,
                                         status="complete"))
                    file.flush()
                def progress(index, expected, best):
                    if index == expected or index % max(1, expected//10) == 0:
                        print(f"p={p}: {index}/{expected}; eltelt={previous_seconds+perf_counter()-search_start:.2f}s; legjobb RME={best:.8f}", flush=True)
                result = exhaustive_search(lambda angles: evaluate_angles(original, angles), candidates, p,
                                           log_candidate, prior, progress)
            search_seconds = previous_seconds + perf_counter()-search_start
            best_all, best_non = result["best_unrestricted"], result["best_non_equiangular"]
            summary = dict(projection_count=p, candidate_count=len(candidates),
                           expected_combinations=result["expected_combinations"],
                           evaluated_combinations=result["evaluated_combinations"],
                           non_equiangular_combinations=result["non_equiangular_combinations"],
                           search_seconds=search_seconds,
                           best_unrestricted_angles=angle_json(best_all["angles"]),
                           best_unrestricted_rme=best_all["rme"],
                           best_non_equiangular_angles=angle_json(best_non["angles"]) if best_non else "",
                           best_non_equiangular_rme=best_non["rme"] if best_non else "", status="complete")
            summaries.append(summary)
            for method, best, label in (("exhaustive_unrestricted", best_all, f"unrestricted_{p:03d}"),
                                        ("exhaustive_non_equiangular", best_non, f"non_equi_{p:03d}")):
                if best is None:
                    comparisons.append(dict(method=method, projection_count=p, angles="", rme="",
                                            is_equiangular="", meets_threshold="", projection_seconds="",
                                            dart_seconds="", evaluation_seconds="", search_seconds=search_seconds,
                                            status="not_applicable", delta_same_count_rme="", delta_reference_rme=""))
                    continue
                # The winning candidate is measured again solely to save its image.
                saved = evaluate_angles(original, best["angles"])
                if saved["rme"] != best["rme"]:
                    raise ValueError("A nyertes újramérése eltér: nem reprodukálható DART.")
                images[label] = saved["reconstruction"]
                save_pair(out / "reconstructions", label, original, saved["reconstruction"])
                comparisons.append(dict(method=method, projection_count=p, angles=angle_json(best["angles"]),
                                        rme=best["rme"], is_equiangular=is_equiangular(best["angles"]),
                                        meets_threshold=best["rme"] <= GOOD_RME,
                                        projection_seconds=best["projection_seconds"], dart_seconds=best["dart_seconds"],
                                        evaluation_seconds=best["evaluation_seconds"], search_seconds=search_seconds,
                                        status="complete", delta_same_count_rme="",
                                        delta_reference_rme=best["rme"]-rme_ref if rme_ref is not None else ""))
            save_csv(out / "search_summary.csv", SUMMARY_FIELDS, summaries)
            save_csv(out / "comparison.csv", COMPARISON_FIELDS, comparisons)

        # All original task2 projection counts plus every searched count are newly measured.
        for p in sorted(set(task2.PROJECTION_COUNTS) | set(counts) | ({p_ref} if p_ref else set())):
            result = evaluate_angles(original, np.linspace(0, 180, p, endpoint=False))
            label = f"uniform_{p:03d}"
            images[label] = result["reconstruction"]
            save_pair(out / "reconstructions", label, original, result["reconstruction"])
            comparisons.append(dict(method="uniform", projection_count=p, angles=angle_json(result["angles"]),
                                    rme=result["rme"], is_equiangular=True,
                                    meets_threshold=result["rme"] <= GOOD_RME,
                                    projection_seconds=result["projection_seconds"], dart_seconds=result["dart_seconds"],
                                    evaluation_seconds=result["evaluation_seconds"], search_seconds="", status="complete",
                                    delta_same_count_rme=0.0,
                                    delta_reference_rme=result["rme"]-rme_ref if rme_ref is not None else ""))
            print(f"Kontroll p={p}: RME={result['rme']:.8f}; {result['evaluation_seconds']:.3f}s", flush=True)
        uniform_by_p = {r["projection_count"]: r["rme"] for r in comparisons if r["method"] == "uniform"}
        for row in comparisons:
            if row["method"] != "uniform" and row["status"] == "complete":
                row["delta_same_count_rme"] = row["rme"]-uniform_by_p[row["projection_count"]]
        save_csv(out / "comparison.csv", COMPARISON_FIELDS, comparisons)
        write_rme_runtime_tables(out, comparisons, counts)
        _plot_results(out, summaries, comparisons, original, images)
        save_focused_overviews(out, original, images)
        wall_seconds = perf_counter()-wall_start
        config.update(status="complete", wall_seconds=wall_seconds)
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        _write_analysis(out, config, summaries, comparisons, wall_seconds)
        print(f"Teljes futás: {wall_seconds:.3f}s; eredmények: {out}", flush=True)
    except BaseException as error:
        config.update(status="partial" if isinstance(error, KeyboardInterrupt) else "failed",
                      wall_seconds=perf_counter()-wall_start)
        config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--angle-step", type=int, default=20, help="Egyenletes jelöltrács lépése fokban (alap: 20)")
    parser.add_argument("--candidates", type=float, nargs="+", help="Explicit jelöltszögek fokban")
    parser.add_argument("--projection-counts", type=int, nargs="+", help="Keresett vetületszámok")
    parser.add_argument("--reference-file", type=Path, default=TASK2_OUTPUT_DIR / "rme_values.csv")
    parser.add_argument("--output-dir", type=Path, help="Külön eredménykönyvtár")
    parser.add_argument("--resume", action="store_true", help="Ellenőrzött, megszakadt futás folytatása")
    parser.add_argument("--dry-run", action="store_true", help="Kombinációszámok kiírása mérés nélkül")
    exports = parser.add_mutually_exclusive_group()
    exports.add_argument("--export-tables-from", type=Path, metavar="DIR",
                         help="CSV-k és RME-ábrák készítése korábbi, teljes mérésből új rekonstrukció nélkül")
    exports.add_argument("--export-overviews-from", type=Path, metavar="DIR",
                         help="Két négy paneles kép készítése mentett rekonstrukciókból")
    args = parser.parse_args(argv)
    if args.export_tables_from is not None:
        for path in export_tables_from_completed_run(args.export_tables_from):
            print(path)
        return
    if args.export_overviews_from is not None:
        for path in export_overviews_from_completed_run(args.export_overviews_from):
            print(path)
        return
    if args.angle_step < 1 or args.angle_step > 179:
        parser.error("Az angle-step 1..179 közötti egész fok legyen.")
    run(args)


if __name__ == "__main__":
    main()
