"""Figures 2 and 3: a reconstruction (left) and its step function (right), for
one V1/V2 neuron and one extrastriate neuron each.

    python analysis/supporting/make_figures_2_3.py [output folder]

Everything is drawn from the SWC files in data/Briggs, so no earlier run is
needed: the reconstructions with neurotopo.utils.plot_swc, and the step
functions with the pipeline's own calculate_leaf and
calculate_spread_descriptor with plotting switched on (the plotting function
itself, not a reimplementation). The panels are then trimmed of white margin,
scaled to fixed cells without changing their proportions, and lettered.

Default output folder: figures/results/plots/manuscript_figures/.
"""
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from PIL import Image, ImageChops, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402

config.PLOT_STEP_FUNCTION = False
config.PLOT_NEURON = False

import neurotopo.descriptors as d  # noqa: E402
import neurotopo.utils as utl  # noqa: E402
from neurotopo.neuron_processor import process_swc_directory  # noqa: E402

# Representative neurons (the ones in the published panels).
FIGURES = {
    "Figure2.png": ("leaf", ["32315V1_3Slice8Cell2", "31_3_3_PLLS"]),
    "Figure3.png": ("spread", ["72715_V1_2slice10", "31_3_3_PLLS"]),
}

# Font sizes in points, before the panels are scaled into the figure.
NEURON_TITLE_FS = 17      # "2D SWC Projection: <neuron>"
SCALEBAR_FS = 15           # "100 µm"
STEP_TITLE_FS = 21        # "Leaf for <neuron>", "Spread for <neuron>"

# Cell sizes of the composite, px at 300 dpi.
W_LEFT, W_RIGHT, ROW_H, ROW_GAP = 1100, 1700, 1350, 40
LETTER_PX = 80


def letter_font(size=LETTER_PX):
    """Arial Bold where it exists (Windows), else matplotlib's DejaVu Sans Bold."""
    try:
        return ImageFont.truetype("arialbd.ttf", size)
    except OSError:
        bold = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"
        return ImageFont.truetype(str(bold), size)


def trim(im, pad=30):
    """Crop the white margin, keeping `pad` px around the drawing."""
    im = im.convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    box = (max(box[0] - pad, 0), max(box[1] - pad, 0),
           min(box[2] + pad, im.width), min(box[3] + pad, im.height))
    return im.crop(box)


def fit(im, w, h):
    """Scale `im` to fit a w x h cell without changing its proportions, centred."""
    s = min(w / im.width, h / im.height)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), "white")
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def load_neurons():
    """Parse every reconstruction once; returns {neuron_name: neuron entry}."""
    neuron_data, _, _ = process_swc_directory()
    return neuron_data


def render_neuron(neuron_data, name, folder, title_fs=NEURON_TITLE_FS, scalebar_fs=SCALEBAR_FS):
    """Draw one reconstruction with plot_swc; returns the PNG path."""
    entry = neuron_data[name]
    utl.plot_swc(entry["swc_df"], name, entry["class"], str(folder),
                 title_fontsize=title_fs, scalebar_fontsize=scalebar_fs)
    return Path(folder) / f"{entry['class']}_{name}.png"


def render_step_function(neuron_data, descriptor, name, folder):
    """Draw one step function with the pipeline's own plotting; returns the PNG path."""
    entry = neuron_data[name]
    config.DESCRIPTORS_DIRECTORY = str(folder)
    d.STEP_PLOT_TITLE_FONTSIZE = STEP_TITLE_FS
    config.PLOT_STEP_FUNCTION = True
    try:
        if descriptor == "leaf":
            d.calculate_leaf(entry)
        else:
            d.calculate_spread_descriptor(entry)
    finally:
        config.PLOT_STEP_FUNCTION = False
    return (Path(folder) / "step_functions" / f"{descriptor}_step_functions"
            / f"{entry['class']}_{name}_{descriptor}.png")


def compose(rows, out_path):
    canvas = Image.new("RGB", (W_LEFT + W_RIGHT, ROW_H * len(rows) + ROW_GAP * (len(rows) - 1)), "white")
    draw = ImageDraw.Draw(canvas)
    letters = iter("abcd")
    font = letter_font()
    for r, (neuron_png, step_png) in enumerate(rows):
        y = r * (ROW_H + ROW_GAP)
        for x, w, png in ((0, W_LEFT, neuron_png), (W_LEFT, W_RIGHT, step_png)):
            canvas.paste(fit(trim(Image.open(png)), w, ROW_H), (x, y))
            draw.text((x + 25, y + 10), next(letters), fill="black", font=font)
    canvas.save(out_path, dpi=(300, 300))
    print("wrote", out_path, canvas.size)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else (
        Path(config.PLOTS_DIRECTORY) / "manuscript_figures")
    out.mkdir(parents=True, exist_ok=True)
    neuron_data = load_neurons()
    with tempfile.TemporaryDirectory() as tmp:
        for filename, (descriptor, names) in FIGURES.items():
            rows = [(render_neuron(neuron_data, n, tmp),
                     render_step_function(neuron_data, descriptor, n, tmp)) for n in names]
            compose(rows, out / filename)


if __name__ == "__main__":
    main()
