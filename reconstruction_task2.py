"""2. feladat: bináris képrekonstrukció DART-tal, FBP nélkül.

Futtatás: python reconstruction_task2.py
Függőségek: numpy, scipy, scikit-image, matplotlib.
DART: Batenburg és Sijbers (2011), doi:10.1109/TIP.2011.2131661.
Az algebrai rész saját, maszkolt SIRT; a párhuzamos vetítő pixelalapú,
lineárisan interpoláló diszkrét Radon-operátor, pontos transzponálttal.
Ez nem a skimage radon forgatásos diszkretizációja; a két feladat
eredménye ezért nem kizárólag a rekonstrukciós módszerben különbözik.
"""

import csv
from pathlib import Path

import matplotlib
import numpy as np
from scipy import ndimage, sparse
from skimage import color, io, transform, util
from skimage.filters import threshold_otsu

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "image.png"
OUTPUT_DIR = BASE_DIR / "result_task2"
IMAGE_SIZE = 256
PROJECTION_COUNTS = (180, 160, 140, 120, 100, 80, 60, 40, 30, 20, 10, 5, 4, 3, 2)
INITIAL_SIRT_STEPS = 100
DART_ITERATIONS = 40
INNER_SIRT_STEPS = 15
RANDOM_FREE_PROBABILITY = 0.01
SMOOTHING_SIGMA = 0.5
RANDOM_SEED = 42
GOOD_RME = 0.01


def load_binary_image(path: Path) -> np.ndarray:
    image = util.img_as_float(io.imread(path))
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = color.rgba2rgb(image)
        image = color.rgb2gray(image)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("Érvénytelen képadatok.")
    image = transform.resize(image, (IMAGE_SIZE, IMAGE_SIZE), anti_aliasing=True)
    if np.ptp(image) == 0:
        raise ValueError("A kép egyszínű, nincs elkülöníthető alakzat.")
    # Automatikus küszöb a két intenzitásosztály szétválasztásához.
    return image > threshold_otsu(image)


def projection_matrix(size: int, angles: np.ndarray) -> tuple[sparse.csr_matrix, int]:
    """Minden pixel súlyát a két szomszédos detektorhelyre osztjuk.

    A detektor a teljes képátlót lefedi: a sarkok sem vesznek el.
    A szinogram lapított sorrendje: szög, azon belül detektorpozíció.
    """
    detector_count = int(np.ceil(np.sqrt(2) * size)) + 2
    y, x = np.indices((size, size), dtype=np.float32)
    x = x.ravel() - (size - 1) / 2
    y = y.ravel() - (size - 1) / 2
    pixel_indices = np.arange(size * size, dtype=np.int32)
    rows, cols, weights = [], [], []
    for index, angle in enumerate(np.deg2rad(angles)):
        position = x * np.cos(angle) - y * np.sin(angle) + (detector_count - 1) / 2
        lower = np.floor(position).astype(np.int32)
        fraction = position - lower
        rows.extend((index * detector_count + lower, index * detector_count + lower + 1))
        cols.extend((pixel_indices, pixel_indices))
        weights.extend((1 - fraction, fraction))
    matrix = sparse.coo_matrix(
        (np.concatenate(weights).astype(np.float32),
         (np.concatenate(rows), np.concatenate(cols))),
        shape=(len(angles) * detector_count, size * size),
    ).tocsr()
    matrix.eliminate_zeros()
    return matrix, detector_count


def sirt(matrix: sparse.csr_matrix, target: np.ndarray,
         initial: np.ndarray, steps: int) -> np.ndarray:
    """Normalizált SIRT az átadott (akár csak szabad) változókon."""
    row_sum = np.asarray(matrix.sum(axis=1)).ravel()
    column_sum = np.asarray(matrix.sum(axis=0)).ravel()
    row_scale = np.divide(1, row_sum, out=np.zeros_like(row_sum), where=row_sum > 0)
    column_scale = np.divide(1, column_sum, out=np.zeros_like(column_sum), where=column_sum > 0)
    transpose = matrix.T.tocsr()
    values = initial.copy()
    for _ in range(steps):
        residual = (target - matrix @ values) * row_scale
        values += column_scale * (transpose @ residual)
        np.clip(values, 0, 1, out=values)
    return values


def dart(matrix: sparse.csr_matrix, sinogram: np.ndarray, size: int) -> np.ndarray:
    """A rekonstrukció kizárólag vetületeket és a {0, 1} szürkeszinteket kapja.

    Szegmentálás -> határ + véletlen szabad pixelek -> rögzített pixelek
    vetületének levonása -> maszkolt SIRT -> szabad pixelek simítása.
    A visszaadott eredmény mindig bináris. A legjobb iteráció kiválasztása
    csak a vetületi reziduumon alapul, nem az eredeti képen vagy az RME-n.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    values = sirt(matrix, sinogram, np.zeros(size * size, dtype=np.float32), INITIAL_SIRT_STEPS)
    best = values.reshape(size, size) >= 0.5
    best_residual = float(np.linalg.norm(matrix @ best.ravel().astype(np.float32) - sinogram))
    for _ in range(DART_ITERATIONS):
        segmented = values.reshape(size, size) >= 0.5
        boundary = (ndimage.maximum_filter(segmented, size=3, mode="nearest") !=
                    ndimage.minimum_filter(segmented, size=3, mode="nearest"))
        free = (boundary | (rng.random((size, size)) < RANDOM_FREE_PROBABILITY)).ravel()
        if not free.any():
            break
        fixed = segmented.ravel().astype(np.float32)
        fixed[free] = 0
        residual_target = sinogram - matrix @ fixed
        free_matrix = matrix[:, free]
        updated = sirt(free_matrix, residual_target, values[free], INNER_SIRT_STEPS)
        values = fixed
        values[free] = updated
        smooth = ndimage.gaussian_filter(values.reshape(size, size), SMOOTHING_SIGMA)
        values[free] = smooth.ravel()[free]
        candidate = values.reshape(size, size) >= 0.5
        residual = float(np.linalg.norm(matrix @ candidate.ravel().astype(np.float32) - sinogram))
        if residual < best_residual:
            best, best_residual = candidate.copy(), residual
        if best_residual == 0:
            break
    return best


def relative_mean_error(original: np.ndarray, reconstructed: np.ndarray) -> float:
    # MATLAB_Radon.pdf: sum(|O-R|) / sum(O); binárisan eltérő / fehér pixel.
    if original.shape != reconstructed.shape:
        raise ValueError("A képek mérete nem egyezik.")
    foreground = np.count_nonzero(original)
    if foreground == 0:
        raise ValueError("Az RME nem értelmezhető teljesen fekete referencia esetén.")
    return float(np.count_nonzero(original != reconstructed) / foreground)


def save_sinogram(sinogram: np.ndarray, detector_count: int, projection_count: int) -> None:
    figure, axis = plt.subplots(figsize=(9, 6))
    display = axis.imshow(sinogram.reshape(projection_count, detector_count).T,
                          cmap="gray", aspect="auto", extent=(0, 180, detector_count, 0))
    axis.set(title=f"Szinogram – {projection_count} párhuzamos vetület",
             xlabel="Vetületi szög (fok)", ylabel="Detektorpozíció")
    figure.colorbar(display, ax=axis, label="Diszkrét vonalintegrál")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / f"sinogram_{projection_count}.png", dpi=160)
    plt.close(figure)


def save_overview(results: list[tuple[int, np.ndarray, float]]) -> None:
    rows = (len(results) + 3) // 4
    figure, axes = plt.subplots(rows, 4, figsize=(12, 3 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (count, reconstruction, error) in zip(axes.flat, results):
        axis.imshow(reconstruction, cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"{count} vetület | RME = {error:.4%}")
    figure.suptitle("DART – bináris rekonstrukciók")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "overview.png", dpi=160)
    plt.close(figure)


def save_rme_results(errors: list[tuple[int, float]]) -> None:
    ordered = sorted(errors)
    with (OUTPUT_DIR / "rme_values.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("projection_count", "rme"))
        writer.writerows(ordered)
    acceptable = [count for i, (count, _) in enumerate(ordered)
                  if all(error <= GOOD_RME for _, error in ordered[i:])]
    minimum = min(acceptable) if acceptable else None
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(*zip(*ordered), marker="o", label="Mért RME")
    axis.axhline(GOOD_RME, color="tab:red", linestyle="--", label=f"Jó minőség: RME ≤ {GOOD_RME:.0%}")
    if minimum is not None:
        axis.axvline(minimum, color="tab:green", linestyle=":", label=f"Javasolt minimum: {minimum}")
    axis.set(title="DART: rekonstrukciós hiba a vetületszám függvényében",
             xlabel="Vetületek száma (logaritmikus skála)", ylabel="RME", xscale="log")
    axis.set_xticks([n for n, _ in ordered], labels=[str(n) for n, _ in ordered])
    axis.minorticks_off()
    axis.tick_params(axis="x", labelrotation=45)
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "rme_plot.png", dpi=180)
    plt.close(figure)

    lines = ["DART-rekonstrukció: a vetületszám és a rekonstrukciós hiba elemzése", "",
             "RME = eltérő pixelek száma / az eredeti kép fehér pixeleinek száma.",
             "Az 1%-os RME az eredeti fehér terület 1%-ának megfelelő pixelhibát jelent.",
             f"A jó minőség előre rögzített feltétele: RME <= {GOOD_RME:.2%}.", "",
             *[f"{n:3d} vetület: RME = {error:.8f} ({error:.4%})" for n, error in ordered], ""]
    if minimum is not None:
        lines.append(f"Javasolt legkisebb vizsgált vetületszám: {minimum}. Ettől kezdve minden nagyobb vizsgált szám is teljesíti a hibaküszöböt.")
        previous = [n for n, _ in ordered if n < minimum]
        if previous:
            lines.append(f"A küszöbátmenet a vizsgált pontok alapján {max(previous)} és {minimum} vetület között található.")
            if minimum - max(previous) > 1:
                lines.append("A két érték közötti egész vetületszámokat nem vizsgáltuk.")
        else:
            lines.append("Már a legkisebb vizsgált szám is megfelel; ennél kisebb értékekről nincs mérés.")
    else:
        lines.append("Nincs olyan vizsgált vetületszám, amelytől minden nagyobb vizsgált érték is teljesíti a hibaküszöböt.")
    increases = sum(b[1] > a[1] + 1e-12 for a, b in zip(ordered, ordered[1:]))
    lines.extend([f"A szomszédos mérések között {increases} esetben nőtt az RME több vetület mellett.",
                  "Az iteratív, szegmentáló eljárás hibája nem szükségszerűen monoton; a szögkészletek sem mind egymás részhalmazai.",
                  "A javaslat erre a képre, egyenletes [0, 180) szögekre, zajmentes szimulációra és a megadott paraméterekre vonatkozik.",
                  "Más képre, mérési zajra vagy más véletlen magra ez nem általános minőségi garancia.",
                  "A vetületképzés és a rekonstrukció ugyanazt a diszkrét operátort használja; nincs modellezési eltérés a szimulációban.",
                  "A task1 forgatásos Radon-operátora eltér ettől, így a két mérés nem szigorúan kontrollált algoritmus-összehasonlítás.", "",
                  f"Paraméterek: kezdeti SIRT={INITIAL_SIRT_STEPS}, DART={DART_ITERATIONS}, belső SIRT={INNER_SIRT_STEPS},",
                  f"véletlen szabad arány={RANDOM_FREE_PROBABILITY}, simítás szigma={SMOOTHING_SIGMA}, seed={RANDOM_SEED}.",
                  "DART-forrás: https://doi.org/10.1109/TIP.2011.2131661"])
    (OUTPUT_DIR / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Javasolt minimum (RME <= {GOOD_RME}): {minimum}", flush=True)


def main() -> None:
    original = load_binary_image(INPUT_FILE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    io.imsave(OUTPUT_DIR / "original_binary.png", original.astype(np.uint8) * 255, check_contrast=False)
    results, errors = [], []
    for count in PROJECTION_COUNTS:
        angles = np.linspace(0, 180, count, endpoint=False)
        matrix, detector_count = projection_matrix(IMAGE_SIZE, angles)
        sinogram = matrix @ original.ravel().astype(np.float32)
        if count == max(PROJECTION_COUNTS):
            save_sinogram(sinogram, detector_count, count)
        reconstructed = dart(matrix, sinogram, IMAGE_SIZE)
        error = relative_mean_error(original, reconstructed)
        results.append((count, reconstructed, error))
        errors.append((count, error))
        io.imsave(OUTPUT_DIR / f"reconstruction_{count:03d}.png",
                  reconstructed.astype(np.uint8) * 255, check_contrast=False)
        io.imsave(OUTPUT_DIR / f"difference_{count:03d}.png",
                  (original != reconstructed).astype(np.uint8) * 255, check_contrast=False)
        print(f"{count:3d} vetulet: RME = {error:.8f}", flush=True)
        del matrix
    save_overview(results)
    save_rme_results(errors)
    print(f"Eredmenyek: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
