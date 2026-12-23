"""Figure 4: the five representative reconstructions.

    python analysis/supporting/make_manuscript_figures.py   # writes the selection
    python analysis/supporting/make_figure_4.py [output folder]

The five neurons are the ones make_manuscript_figures.py selects
(representative_neurons.csv): the neuron nearest the centroid of each cluster,
of each anatomical group, and of the extrastriate neurons assigned to the
V1/V2 cluster. Each is drawn with neurotopo.utils.plot_swc, trimmed of white
margin and scaled by one common factor, so that titles and scale-bar labels are
the same size in every panel (the arbor itself fills each plot, as in Figs. 2
and 3, so each panel has its own scale bar).

Default output folder: figures/results/plots/manuscript_figures/.
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures_2_3 as f23  # noqa: E402  (also sets up config and neurotopo)
import config  # noqa: E402

# Panel letter, selection row in representative_neurons.csv, and the position of
# the top centre of the panel on the canvas (px).
PANELS = [
    ("a", "cluster 1 centroid", (420, 20)),
    ("b", "PMLS/PLLS/21a class centroid", (1690, 20)),
    ("c", "cluster 2 centroid", (530, 1185)),
    ("d", "V1/V2 class centroid", (1700, 1185)),
    ("e", "PMLS/PLLS/21a in opposite cluster", (1150, 2365)),
]
# Dark label boxes: centre (px) and lines of text.
LABELS = [
    ((1125, 440), ["Extrastriate", "(PMLS/PLLS/area 21a)"]),
    ((1125, 1650), ["V1/V2"]),
    ((375, 2830), ["Assigned against its", "area of origin"]),
]

NEURON_TITLE_FS = 24      # pt in the 8 x 8 in plot_swc figure
SCALEBAR_FS = 18
SCALE = 0.48              # one factor for all five panels
CANVAS_W = 2250
MARGIN = 40               # white space kept below the lowest panel
LABEL_FONT_PX = 44
LETTER_PX = 80


def bold_font(size):
    return f23.letter_font(size)


def label_box(draw, centre, lines):
    font = bold_font(LABEL_FONT_PX)
    gap = 14
    sizes = [font.getbbox(s) for s in lines]
    w = max(b[2] - b[0] for b in sizes)
    h = sum(b[3] - b[1] for b in sizes) + gap * (len(lines) - 1)
    pad_x, pad_y = 36, 30
    cx, cy = centre
    draw.rounded_rectangle([cx - w / 2 - pad_x, cy - h / 2 - pad_y,
                            cx + w / 2 + pad_x, cy + h / 2 + pad_y],
                           radius=8, fill="#262626")
    y = cy - h / 2
    for s, b in zip(lines, sizes):
        draw.text((cx - (b[2] - b[0]) / 2 - b[0], y - b[1]), s, fill="white", font=font)
        y += b[3] - b[1] + gap


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(config.PLOTS_DIRECTORY) / "manuscript_figures")
    out.mkdir(parents=True, exist_ok=True)
    selection_csv = Path(config.PLOTS_DIRECTORY) / "manuscript_figures" / "representative_neurons.csv"
    if not selection_csv.exists():
        sys.exit(f"{selection_csv} not found: run make_manuscript_figures.py first")
    selection = pd.read_csv(selection_csv).set_index("selection")["neuron"]

    neuron_data = f23.load_neurons()
    placed = []
    with tempfile.TemporaryDirectory() as tmp:
        for letter, row, (cx, top) in PANELS:
            name = selection[row]
            png = f23.render_neuron(neuron_data, name, tmp,
                                    title_fs=NEURON_TITLE_FS, scalebar_fs=SCALEBAR_FS)
            im = f23.trim(Image.open(png), pad=0)
            im = im.resize((round(im.width * SCALE), round(im.height * SCALE)), Image.LANCZOS)
            placed.append((letter, name, im, (round(cx - im.width / 2), top)))

    height = max(y + im.height for _, _, im, (_, y) in placed) + MARGIN
    canvas = Image.new("RGB", (CANVAS_W, height), "white")
    for letter, name, im, (x, y) in placed:
        if x < 0 or x + im.width > CANVAS_W:
            sys.exit(f"panel {letter} ({name}) does not fit: x {x}..{x + im.width}")
        # Panels may share white margin with a neighbour: keep the darker pixel.
        region = canvas.crop((x, y, x + im.width, y + im.height))
        canvas.paste(ImageChops.darker(region, im), (x, y))
        print(f"panel {letter}: {name} at x {x}..{x + im.width}, y {y}..{y + im.height}")

    draw = ImageDraw.Draw(canvas)
    letter_font = bold_font(LETTER_PX)
    for letter, _, im, (x, y) in placed:
        draw.text((x - 10, y + 70), letter, fill="black", font=letter_font)
    for centre, lines in LABELS:
        label_box(draw, centre, lines)

    canvas.save(out / "Figure4.png", dpi=(300, 300))
    print("wrote", out / "Figure4.png", canvas.size)


if __name__ == "__main__":
    main()
