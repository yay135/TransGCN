"""Shared, dependency-light grid compositor for Figure 6 panels."""

from __future__ import annotations

import os
import tempfile
from math import ceil
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a common regular font, with a portable fallback."""
    candidates = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    )
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def compose_grid(
    panels: Sequence[tuple[str, str]],
    input_dir: Path,
    output_path: Path,
    *,
    columns: int = 4,
    gutter: int = 24,
    label_size: int = 68,
) -> None:
    """Compose labeled square panels into one RGB PNG."""
    if columns < 1:
        raise ValueError("columns must be at least 1")

    paths = [(label, input_dir / filename) for label, filename in panels]
    missing = [str(path) for _, path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Figure 6 panel(s):\n" + "\n".join(missing))

    # The source panels are small and uniform (900x900), so keeping them at
    # native resolution avoids interpolation and makes composition inexpensive.
    images = [Image.open(path).convert("RGB") for _, path in paths]
    panel_width = max(image.width for image in images)
    panel_height = max(image.height for image in images)
    rows = ceil(len(images) / columns)

    canvas_width = columns * panel_width + (columns + 1) * gutter
    canvas_height = rows * panel_height + (rows + 1) * gutter
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    font = _load_font(label_size)

    for index, ((label, _), image) in enumerate(zip(paths, images)):
        row, column = divmod(index, columns)
        x = gutter + column * (panel_width + gutter)
        y = gutter + row * (panel_height + gutter)
        canvas.paste(image, (x, y))

        # Use a plain, larger regular-weight panel letter without a shroud.
        bbox = draw.textbbox((0, 0), label, font=font)
        draw.text((x + 16 - bbox[0], y + 12 - bbox[1]), label,
                  fill="black", font=font)

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Save beside the target and replace it atomically. This avoids a Windows
    # Pillow OSError when an existing composite is being previewed or indexed.
    fd, temporary_name = tempfile.mkstemp(
        prefix=f"{output_path.stem}.", suffix=".png", dir=str(output_path.parent)
    )
    os.close(fd)
    try:
        canvas.save(temporary_name, format="PNG", dpi=(300, 300), optimize=True)
        os.replace(temporary_name, str(output_path))
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)
    print(f"Saved {output_path} ({canvas.width}x{canvas.height}px)")
