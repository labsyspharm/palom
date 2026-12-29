"""Convert a bright-field RGB slide palom can read (.svs, .ndpi, .vsi, .qptiff,
OME-TIFF) to a pyramidal OME-TIFF, JPEG-compressed or lossless, keeping the
pixel size.

    palom-bf-convert run slide.ndpi slide-jpeg.ome.tif
    palom-bf-convert run slide.ndpi slide.ome.tif --compression zlib
"""

import pathlib

import numpy as np
import tifffile
from loguru import logger

from palom import __version__
from palom.cli.align_he import get_reader
from palom.cli.compress_rgb_jpeg import TILE_SIZE, error, write_rgb_pyramid


def convert_bf(
    input: str | pathlib.Path,
    output: str | pathlib.Path,
    compression: str = "jpeg",
    pixel_size: float | None = None,
    level: int = 0,
    num_threads: int = 0,
):
    """`compression`: "jpeg" (quality 90) or a lossless codec such as "zlib".
    `pixel_size` (µm) overrides the file's own; the conversion refuses to run
    when the file has none and none is given. `level` picks the input pyramid
    level to start from (0 = full resolution, 1 = 2x down on a 2x pyramid); the
    output pixel size scales with it."""
    input, output = pathlib.Path(input), pathlib.Path(output)
    if not output.name.endswith((".ome.tif", ".ome.tiff")):
        error(output, "Output must end with .ome.tif or .ome.tiff")
    if output.exists():
        error(output, "Output file exists, remove before continuing")

    reader = get_reader(input)(input, pixel_size=pixel_size)
    img = reader.pyramid[level]
    if img.shape[0] != 3 or img.dtype != np.uint8:
        error(input, f"Input must be 8-bit RGB; found {img.shape[0]} x {img.dtype}")
    if not reader.has_pixel_size:
        error(input, "No pixel size in the file's metadata; pass --pixel_size (µm)")
    px_size = reader.pixel_size * reader.level_downsamples[level]
    logger.info(
        f"{input.name} level {level}: {img.shape[2]} x {img.shape[1]} px,"
        f" {px_size} µm/px, {compression}"
    )

    def tiles0():
        # Decode one strip of tiles at a time -- dask reads the strip's chunks in
        # parallel, and RAM holds ~one strip (1024 px x full width x RGB), never
        # the slide. All three channels come from the same decode.
        ts = TILE_SIZE
        for y in range(0, img.shape[1], ts):
            strip = img[:, y : y + ts].compute(num_workers=num_threads or None)
            strip = np.moveaxis(strip, 0, -1)
            for x in range(0, img.shape[2], ts):
                yield strip[:, x : x + ts].copy()

    ome = tifffile.OmeXml(Creator=f"palom {__version__}")
    ome.addimage(
        np.uint8,
        (*img.shape[1:], 3),
        (1, 1, 1, *img.shape[1:], 3),
        axes="YXS",
        PhysicalSizeX=px_size,
        PhysicalSizeXUnit="µm",
        PhysicalSizeY=px_size,
        PhysicalSizeYUnit="µm",
    )
    write_rgb_pyramid(
        tiles0(),
        img.shape[1:],
        output,
        ome.tostring(),
        software=f"palom {__version__}",
        compression=compression,
        num_threads=num_threads,
    )


def main():
    import fire

    fire.Fire({"run": convert_bf})


if __name__ == "__main__":
    import sys

    sys.exit(main())
