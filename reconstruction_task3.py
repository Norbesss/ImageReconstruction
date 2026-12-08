"""3. feladat: eltolt ekvianguláris vetületek teljes rácskeresése DART-tal.

Futtatás: python reconstruction_task3.py [--offset-step 1] [--counts 5 4 3 2 1]
A rekonstrukciót és a vetítési modellt változatlanul a 2. feladat adja.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import skimage
from skimage import io

import reconstruction_task2 as task2
from reconstruction_task2 import (
    INPUT_FILE, IMAGE_SIZE, GOOD_RME, PROJECTION_COUNTS,
    OUTPUT_DIR as TASK2_OUTPUT_DIR,
    load_binary_image, projection_matrix, dart, relative_mean_error,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "results_task3"
HISTORY_FIELDS = (
    "projection_count", "offset_deg", "angles_deg", "rme",
    "projection_seconds", "reconstruction_seconds", "evaluation_seconds",
)
COMPARISON_FIELDS = (
    "projection_count", "uniform_rme", "best_rme", "best_offset_deg",
    "best_angles_deg", "rme_improvement_pp", "candidate_count",
    "uniform_projection_seconds", "uniform_reconstruction_seconds",
    "best_projection_seconds", "best_reconstruction_seconds", "search_seconds",
    "meets_good_rme", "meets_baseline_rme",
)


def generate_angles(projection_count: int, offset: float = 0.0) -> np.ndarray:
    if isinstance(projection_count, bool) or not isinstance(projection_count, (int, np.integer)) or projection_count < 1:
        raise ValueError("A vetületszám pozitív egész legyen.")
    beta = 180.0 / projection_count
    if not np.isfinite(offset) or not 0 <= offset < beta or math.isclose(offset, beta, abs_tol=1e-12, rel_tol=0):
        raise ValueError("A kezdőszögnek a [0, 180/p) tartományba kell esnie.")
    angles = np.linspace(0.0, 180.0, projection_count, endpoint=False) + offset
    if np.any(angles >= 180.0):
        raise ValueError("Lebegőpontos kerekítés miatt 180 fokos szög keletkezett.")
    return angles


def offset_grid(projection_count: int, step: float = 1.0) -> list[float]:
    generate_angles(projection_count)
    beta = 180.0 / projection_count
    if not np.isfinite(step) or step <= 0:
        raise ValueError("A kezdőszög-lépés pozitív és véges legyen.")
    values = []
    for index in range(math.ceil(beta / step)):
        value = index * step
        if value < beta and not (index and math.isclose(value, beta, abs_tol=1e-12, rel_tol=0)):
            values.append(float(value))
    return values


def evaluate_angles(original: np.ndarray, angles: np.ndarray) -> dict:
    if original.shape != (IMAGE_SIZE, IMAGE_SIZE) or original.dtype != np.bool_:
        raise ValueError("A referenciaképnek a task2 256×256-os bináris képének kell lennie.")
    if len(angles) < 1 or not np.isfinite(angles).all() or np.any(angles < 0) or np.any(angles >= 180):
        raise ValueError("Érvénytelen vetületi szögek.")
    start = perf_counter()
    matrix, _ = projection_matrix(IMAGE_SIZE, angles)
    sinogram = matrix @ original.ravel().astype(np.float32)
    projection_seconds = perf_counter() - start
    start = perf_counter()
    reconstruction = dart(matrix, sinogram, IMAGE_SIZE)
    reconstruction_seconds = perf_counter() - start
    start = perf_counter()
    if reconstruction.shape != original.shape or not np.isin(reconstruction, [0, 1]).all():
        raise ValueError("A DART nem 256×256-os bináris képet adott vissza.")
    rme = relative_mean_error(original, reconstruction)
    evaluation_seconds = perf_counter() - start
    return dict(angles=angles.tolist(), reconstruction=reconstruction, rme=rme,
                projection_seconds=projection_seconds,
                reconstruction_seconds=reconstruction_seconds,
                evaluation_seconds=evaluation_seconds)


def task2_minimum(rows: list[dict], expected_counts=PROJECTION_COUNTS) -> tuple[int, float] | None:
    counts = set(expected_counts)
    if len(rows) != len(counts) or {int(r["projection_count"]) for r in rows} != counts:
        raise ValueError("A task2 referenciasora hiányos vagy ismételt vetületszámot tartalmaz.")
    errors = {}
    for row in rows:
        count, value = int(row["projection_count"]), float(row["rme"])
        if count <= 0 or not math.isfinite(value) or value < 0:
            raise ValueError("A task2 referenciasora érvénytelen RME-értéket tartalmaz.")
        errors[count] = value
    ordered = sorted(counts)
    for index, count in enumerate(ordered):
        if all(errors[later] <= GOOD_RME for later in ordered[index:]):
            return count, errors[count]
    return None


def search_best_offset(original, projection_count, offset_step=1.0,
                       evaluator=evaluate_angles, on_candidate=None, progress=False) -> dict:
    grid = offset_grid(projection_count, offset_step)
    start = perf_counter()
    baseline = best = None
    history = []
    for index, offset in enumerate(grid, 1):
        result = evaluator(original, generate_angles(projection_count, offset))
        row = dict(projection_count=projection_count, offset_deg=offset,
                   angles_deg=json.dumps(result["angles"], ensure_ascii=False), rme=float(result["rme"]),
                   projection_seconds=float(result["projection_seconds"]),
                   reconstruction_seconds=float(result["reconstruction_seconds"]),
                   evaluation_seconds=float(result["evaluation_seconds"]))
        if not math.isfinite(row["rme"]) or row["rme"] < 0:
            raise ValueError("Érvénytelen mért RME.")
        history.append(row)
        if offset == 0:
            baseline = result
        if best is None or (row["rme"], offset) < (best["rme"], best["offset_deg"]):
            best = dict(result, offset_deg=offset)
        if on_candidate is not None:
            on_candidate(row)
        if progress:
            print(f"p={projection_count}, alpha={offset:g} deg: {index}/{len(grid)}, "
                  f"RME={row['rme']:.6%}, eltelt={perf_counter()-start:.1f} s", flush=True)
    elapsed = perf_counter() - start
    assert baseline is not None and best is not None and best["rme"] <= baseline["rme"]
    return dict(baseline=baseline, best=best, history=history, search_seconds=elapsed)


def write_csv(path: Path, fields, rows) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_binary(path: Path, image: np.ndarray) -> None:
    io.imsave(path, image.astype(np.uint8) * 255, check_contrast=False)


def local_git_commit(root: Path) -> str | None:
    """HEAD olvasása a repo tulajdonosától függetlenül, Git-konfiguráció írása nélkül."""
    git_dir = root / ".git"
    if git_dir.is_file():
        pointer = git_dir.read_text(encoding="utf-8").strip()
        if not pointer.startswith("gitdir: "):
            return None
        git_dir = (root / pointer[8:]).resolve()
    if not git_dir.is_dir():
        return None
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head if len(head) == 40 else None
    ref = head[5:]
    loose = git_dir / ref
    if loose.is_file():
        return loose.read_text(encoding="utf-8").strip()
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    return None


def draw_plots(output: Path, comparison: list[dict], histories: dict, original,
               reference, reference_count: int, reference_rme: float) -> None:
    ordered = sorted(comparison, key=lambda row: row["projection_count"])
    if not ordered:
        return
    counts = [r["projection_count"] for r in ordered]
    good = [r for r in ordered if r["projection_count"] < reference_count and r["best_rme"] <= GOOD_RME]
    featured = min(good, key=lambda r: r["projection_count"]) if good else min(
        ordered, key=lambda r: (r["best_rme"], r["projection_count"]))
    p = featured["projection_count"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(counts, [100*r["uniform_rme"] for r in ordered], "o-", label="Egyenletes, 0°")
    ax.plot(counts, [100*r["best_rme"] for r in ordered], "s-", label="Legjobb eltolt")
    ax.axhline(100*GOOD_RME, color="crimson", linestyle="--", label="1%-os határ")
    ax.axvline(reference_count, color="gray", linestyle=":", label=f"Task2 referencia: p={reference_count}")
    ax.set(xlabel="Vetületek száma", ylabel="RME (%, logaritmikus skála)",
           title="DART: mért rekonstrukciós hiba", yscale="log")
    ax.set_xticks(counts)
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "rme_comparison.png", dpi=180)
    plt.close(fig)

    rows = histories[p]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([r["offset_deg"] for r in rows], [100*r["rme"] for r in rows], "o-", markersize=3)
    ax.scatter([0], [100*featured["uniform_rme"]], c="gray", zorder=3, label="0°-os referencia")
    ax.scatter([featured["best_offset_deg"]], [100*featured["best_rme"]],
               c="crimson", zorder=3, label="Legjobb eltolás")
    ax.axhline(100*GOOD_RME, color="crimson", linestyle="--", alpha=.5, label="1%-os határ")
    ax.set(xlabel="Kezdőszög α (fok)", ylabel="RME (%)",
           title=f"Teljes eltolásrács, p={p}, lépés={rows[1]['offset_deg'] if len(rows)>1 else 0:g}°")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "offset_rme.png", dpi=180)
    plt.close(fig)

    x = np.arange(len(ordered))
    fig, (once, whole) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    width = .35
    once.bar(x-width/2, [r["uniform_reconstruction_seconds"] for r in ordered], width, label="0°-os DART")
    once.bar(x+width/2, [r["best_reconstruction_seconds"] for r in ordered], width, label="Legjobb DART")
    whole.bar(x, [r["search_seconds"] for r in ordered], .65, color="tab:green", label="Teljes keresés")
    once.set(ylabel="Egy rekonstrukció (s)", title="DART: egyszeri rekonstrukció és teljes keresés")
    whole.set(xlabel="Vetületek száma", ylabel="Teljes keresés (s)")
    whole.set_xticks(x, counts)
    for ax in (once, whole):
        ax.legend()
        ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(output / "runtime_comparison.png", dpi=180)
    plt.close(fig)

    uniform_angles = generate_angles(p)
    best_angles = np.array(json.loads(featured["best_angles_deg"]))
    fig, axes = plt.subplots(2, 1, figsize=(11, 4), sharex=True)
    for ax, angles, title, color in zip(axes, (uniform_angles, best_angles),
                                        ("Egyenletes, α=0°", f"Eltolt, α={featured['best_offset_deg']:g}°"),
                                        ("tab:blue", "tab:orange")):
        ax.eventplot(angles, colors=color, lineoffsets=0, linelengths=.7)
        ax.set_yticks([])
        ax.set_title(title + " | " + ", ".join(f"{a:g}°" for a in angles), fontsize=9)
    axes[-1].set(xlim=(-2, 182), xlabel=f"Detektornormál szöge (fok); Δ=180/{p}={180/p:g}°")
    fig.tight_layout()
    fig.savefig(output / "angle_comparison.png", dpi=180)
    plt.close(fig)

    u = io.imread(output / "reconstructions" / f"uniform_{p:03d}.png") > 0
    b = io.imread(output / "reconstructions" / f"shifted_{p:03d}.png") > 0
    images = [original, reference, u, b, original != reference, original != u, original != b]
    labels = ["Eredeti\nbináris kép", f"Task2: p={reference_count}, α=0°\nRME={reference_rme:.4%}",
              f"Egyenletes: p={p}, α=0°\nRME={featured['uniform_rme']:.4%}",
              f"Eltolt: p={p}, α={featured['best_offset_deg']:g}°\nRME={featured['best_rme']:.4%}",
              "Task2 hiba", "Egyenletes hiba", "Eltolt hiba"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 8), layout="constrained")
    for ax, image, label in zip(axes.flat, images, labels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.suptitle("Fehér hibapixel = eltérés az eredeti képtől")
    fig.savefig(output / "overview.png", dpi=180)
    plt.close(fig)


def write_analysis(output: Path, comparison: list[dict], reference_count: int,
                   reference_rme: float, reference_source: str, offset_step: float,
                   total_seconds: float, histories: dict | None = None) -> None:
    ordered = sorted(comparison, key=lambda r: r["projection_count"])
    uniform_good = [r for r in ordered if r["uniform_rme"] <= GOOD_RME]
    shifted_good = [r for r in ordered if r["best_rme"] <= GOOD_RME]
    below = [r for r in shifted_good if r["projection_count"] < reference_count]
    winner = min(below, key=lambda r: r["projection_count"]) if below else None
    lines = ["3. feladat: eltolt ekvianguláris vetületválasztás DART-tal", "",
             f"Task2 referencia: p2={reference_count}, RME2={reference_rme:.8f} ({reference_rme:.4%}).",
             f"Forrás: {reference_source}. Minőségi határ: RME <= {GOOD_RME:.2%}.",
             f"Rácslépés: {offset_step:g}°. Teljes vizsgált jelöltszám: {sum(r['candidate_count'] for r in ordered)}.",
             f"Összes mért futási idő: {total_seconds:.2f} s.", "",
             "Vetületszámonként: p; legjobb α; szögek; egyenletes RME; eltolt RME; javulás; "
             "egyedi DART-idők; teljes keresési idő:"]
    for r in ordered:
        lines.append(f"p={r['projection_count']}; α={r['best_offset_deg']:g}°; "
                     f"szögek={r['best_angles_deg']}; egyenletes={r['uniform_rme']:.8f}; "
                     f"eltolt={r['best_rme']:.8f}; javulás={r['rme_improvement_pp']:.4f} százalékpont; "
                     f"DART 0°={r['uniform_reconstruction_seconds']:.3f} s, "
                     f"DART legjobb={r['best_reconstruction_seconds']:.3f} s; "
                     f"keresés={r['search_seconds']:.3f} s ({r['candidate_count']} jelölt).")
    lines += ["", f"Legkisebb megfelelő egyenletes p a vizsgált pontok között: "
              f"{min((r['projection_count'] for r in uniform_good), default='nincs')}.",
              f"Legkisebb megfelelő eltolt p a vizsgált pontok között: "
              f"{min((r['projection_count'] for r in shifted_good), default='nincs')}."]
    if winner:
        lines += [f"A p3<p2 és RME3<=1% cél teljesült: p3={winner['projection_count']}, "
                  f"α={winner['best_offset_deg']:g}°, RME3={winner['best_rme']:.8f} ({winner['best_rme']:.4%}).",
                  f"Vetületszám-csökkenés: {100*(reference_count-winner['projection_count'])/reference_count:.1f}%.",
                  f"Szigorú RME3<=RME2: {'igen' if winner['best_rme'] <= reference_rme else 'nem'}; "
                  f"RME3-RME2={100*(winner['best_rme']-reference_rme):+.4f} százalékpont."]
    else:
        lines.append("A p3<p2 és RME3<=1% cél nem teljesült a vizsgált vetületszámokon.")
    if ordered:
        best_any = min(ordered, key=lambda r: (r["best_rme"], r["projection_count"]))
        sensitivity = max(r["uniform_rme"]-r["best_rme"] for r in ordered)
        lines += [f"Legkisebb mért eltolt RME: p={best_any['projection_count']}, "
                  f"α={best_any['best_offset_deg']:g}°, RME={best_any['best_rme']:.4%}.",
                  f"Azonos p mellett a legnagyobb javulás: {100*sensitivity:.4f} százalékpont."]
    if histories:
        lines += ["", "Kezdőszög-érzékenység: a teljes rácson mért legkisebb és legnagyobb RME:"]
        for p in sorted(histories):
            values = [row["rme"] for row in histories[p]]
            lines.append(f"p={p}: {min(values):.4%} – {max(values):.4%}; "
                         f"tartomány={100*(max(values)-min(values)):.4f} százalékpont.")
    lines += ["", "A 0°-os kisebb p sikerét nem tulajdonítjuk az eltolásnak; azonos p-nél a két RME külön szerepel.",
              "A minimum kizárólag a vizsgált vetületszámokra és a megadott véges eltolásrácsra vonatkozik.",
              "A szöghalmazok ekviangulárisak; a referencia ismert, a vetületek zajmentesek.",
              "Egyetlen képet és rögzített véletlen magot vizsgáltunk; más objektumra nem általánosítható.",
              "Az RME a vetületszám függvényében nem szükségszerűen monoton."]
    (output / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offset-step", type=float, default=1.0)
    parser.add_argument("--counts", type=int, nargs="+", help="Kifejezetten vizsgálandó vetületszámok")
    parser.add_argument("--baseline-count", type=int, help="Korábban közölt referencia vetületszám")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    if args.baseline_count is not None and args.baseline_count < 1:
        parser.error("A referencia vetületszáma pozitív legyen.")
    if args.counts and (any(p < 1 for p in args.counts) or len(set(args.counts)) != len(args.counts)):
        parser.error("A vetületszámok pozitívak és egyediek legyenek.")
    try:
        offset_grid(1, args.offset_step)
    except ValueError as exc:
        parser.error(str(exc))
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"A kimeneti mappa nem üres: {output}. Válassz új --output-dir értéket.")
    output.mkdir(parents=True, exist_ok=True)
    for name in ("reconstructions", "differences"):
        (output / name).mkdir()
    total_start = perf_counter()
    original = load_binary_image(INPUT_FILE)
    save_binary(output / "original_binary.png", original)
    source_file = TASK2_OUTPUT_DIR / "rme_values.csv"
    source_note = "a jelenlegi task2 függvényekkel újramért teljes referenciasor"
    if source_file.exists():
        with source_file.open(newline="", encoding="utf-8") as file:
            old_rows = list(csv.DictReader(file))
        try:
            task2_minimum(old_rows)
        except (ValueError, KeyError):
            source_note += "; a meglévő result_task2 CSV hiányos/érvénytelen volt"
    reference_rows = []
    reference_images = {}
    for p in PROJECTION_COUNTS:
        result = evaluate_angles(original, generate_angles(p))
        reference_rows.append(dict(projection_count=p, rme=result["rme"]))
        reference_images[p] = result["reconstruction"] if p == args.baseline_count else None
        print(f"Task2 referencia p={p}: RME={result['rme']:.6%}", flush=True)
    write_csv(output / "task2_reference.csv", ("projection_count", "rme"), sorted(reference_rows, key=lambda r:r["projection_count"]))
    minimum = task2_minimum(reference_rows)
    if minimum is None and args.baseline_count is None:
        raise RuntimeError("Nincs az 1%-os feltételt teljesítő task2 referencia; a mért sor a task2_reference.csv fájlban van.")
    reference_count = args.baseline_count if args.baseline_count is not None else minimum[0]
    reference_row = next((r for r in reference_rows if r["projection_count"] == reference_count), None)
    if reference_row is None:
        result = evaluate_angles(original, generate_angles(reference_count))
        reference_rme = result["rme"]
        reference_image = result["reconstruction"]
        source_note += "; a megadott referencia külön újramérve"
    else:
        reference_rme = reference_row["rme"]
        reference_image = reference_images[reference_count]
        if reference_image is None:
            result = evaluate_angles(original, generate_angles(reference_count))
            reference_image = result["reconstruction"]
            if not math.isclose(result["rme"], reference_rme, abs_tol=1e-12):
                raise RuntimeError("A 0°-os referencia újrafuttatása nem reprodukálható.")
    save_binary(output / "reference_task2.png", reference_image)
    counts = args.counts if args.counts else list(range(reference_count, 0, -1))
    if minimum and args.baseline_count is not None and reference_count != minimum[0]:
        source_note += f"; explicit referencia: {reference_count}, mért task2-minimum: {minimum[0]}"
    commit = local_git_commit(Path(__file__).resolve().parent)
    config = dict(input_file=str(INPUT_FILE), input_sha256=hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
                  task2_sha256=hashlib.sha256(Path(task2.__file__).read_bytes()).hexdigest(),
                  image_size=IMAGE_SIZE, p2=reference_count, rme2=reference_rme,
                  measured_task2_minimum=minimum[0] if minimum else None,
                  reference_source=source_note, good_rme=GOOD_RME,
                  projection_model="reconstruction_task2.projection_matrix; szög majd detektor sorrend",
                  initial_sirt_steps=task2.INITIAL_SIRT_STEPS, dart_iterations=task2.DART_ITERATIONS,
                  inner_sirt_steps=task2.INNER_SIRT_STEPS,
                  random_free_probability=task2.RANDOM_FREE_PROBABILITY,
                  smoothing_sigma=task2.SMOOTHING_SIGMA, random_seed=task2.RANDOM_SEED,
                  counts=counts, offset_step=args.offset_step,
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                                skimage=skimage.__version__, matplotlib=matplotlib.__version__),
                  platform=platform.platform(), processor=platform.processor(), git_commit=commit,
                  complete=False, completed_counts=[], elapsed_seconds=0.0)
    write_json(output / "run_config.json", config)
    comparisons, histories = [], {}
    history_path = output / "search_history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        def append_candidate(row):
            writer.writerow(row)
            file.flush()
        for p in counts:
            search = search_best_offset(original, p, args.offset_step, on_candidate=append_candidate, progress=True)
            baseline, best = search["baseline"], search["best"]
            histories[p] = search["history"]
            for label, item in (("uniform", baseline), ("shifted", best)):
                save_binary(output / "reconstructions" / f"{label}_{p:03d}.png", item["reconstruction"])
                save_binary(output / "differences" / f"{label}_{p:03d}.png", original != item["reconstruction"])
            comparisons.append(dict(projection_count=p, uniform_rme=baseline["rme"], best_rme=best["rme"],
                                    best_offset_deg=best["offset_deg"],
                                    best_angles_deg=json.dumps(best["angles"]),
                                    rme_improvement_pp=100*(baseline["rme"]-best["rme"]),
                                    candidate_count=len(search["history"]),
                                    uniform_projection_seconds=baseline["projection_seconds"],
                                    uniform_reconstruction_seconds=baseline["reconstruction_seconds"],
                                    best_projection_seconds=best["projection_seconds"],
                                    best_reconstruction_seconds=best["reconstruction_seconds"],
                                    search_seconds=search["search_seconds"],
                                    meets_good_rme=best["rme"] <= GOOD_RME,
                                    meets_baseline_rme=best["rme"] <= reference_rme))
            write_csv(output / "comparison.csv", COMPARISON_FIELDS, comparisons)
            config["completed_counts"].append(p)
            config["elapsed_seconds"] = perf_counter()-total_start
            write_json(output / "run_config.json", config)
    draw_plots(output, comparisons, histories, original, reference_image, reference_count, reference_rme)
    config["elapsed_seconds"] = perf_counter()-total_start
    write_analysis(output, comparisons, reference_count, reference_rme, source_note,
                   args.offset_step, config["elapsed_seconds"], histories)
    config["complete"] = True
    config["elapsed_seconds"] = perf_counter()-total_start
    write_json(output / "run_config.json", config)
    print(f"Kész: {output}; teljes idő: {config['elapsed_seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    main()
