# based on
# https://github.com/labsyspharm/ome-tiff-pyramid-tools/blob/master/rgb_merge.py
import concurrent.futures
import multiprocessing
import os
import pathlib
import uuid

import numpy as np
import ome_types
import skimage.transform
import tifffile
import tqdm
import zarr

from loguru import logger

TILE_SIZE = 1024


def error(path, msg):
    logger.error(f"\nERROR: {path}: {msg}")
    raise RuntimeError
    # sys.exit(1)


def compress_rgb(
    input: str | pathlib.Path, output: str | pathlib.Path, num_threads: int = 0
):
    tiff = tifffile.TiffFile(input)
    if len(tiff.series) != 1:
        error(
            input,
            f"Input must contain only one OME image; found {len(tiff.series)}"
            " instead",
        )
    series = tiff.series[0]
    if series.axes not in ["CYX", "SYX"]:
        error(
            input,
            "Input must have shape (channel/sample, height, width); found"
            f" {series.dims} = {series.shape} instead",
        )
    if series.shape[0] != 3:
        error(
            input,
            f"Input must have exactly 3 channels; found {series.shape[0]}" " instead",
        )
    if series.dtype != "uint8":
        error(input, f"Input must have pixel type uint8; found {series.dtype}")

    if pathlib.Path(output).exists():
        error(output, "Output file exists, remove before continuing")

    image0 = zarr.open(series.aszarr(level=0))
    metadata = ome_types.from_xml(tiff.ome_metadata)

    def tiles0():
        ts = TILE_SIZE
        for y in range(0, image0.shape[1], ts):
            for x in range(0, image0.shape[2], ts):
                # Must copy() to provide contiguous array for jpeg encoder.
                yield image0[:, y : y + ts, x : x + ts].transpose(1, 2, 0).copy()

    metadata.uuid = uuid.uuid4().urn
    # Reconfigure metadata for a single 3-sample channel.
    mpixels = metadata.images[0].pixels
    del mpixels.channels[1:]
    del mpixels.planes[1:]
    mpixels.channels[0].name = None
    mpixels.channels[0].samples_per_pixel = 3
    mpixels.tiff_data_blocks = [ome_types.model.TiffData(plane_count=1)]
    mpixels.interleaved = True
    # Drop the optional PyramidResolution annotation rather than recompute it.
    metadata.structured_annotations = [
        a
        for a in metadata.structured_annotations
        if a.namespace != "openmicroscopy.org/PyramidResolution"
    ]
    ome_xml = metadata.to_xml()
    # Hack to work around ome_types always writing the default color.
    ome_xml = ome_xml.replace('Color="-1"', "")

    write_rgb_pyramid(
        tiles0(),
        image0.shape[1:],
        output,
        ome_xml,
        software=tiff.pages[0].software,
        num_threads=num_threads,
    )


def write_rgb_pyramid(
    tiles0, base_shape, output, ome_xml, software=None, compression="jpeg", num_threads=0
):
    """Write an interleaved-RGB pyramidal OME-TIFF.

    `tiles0` yields the level-0 (h, w, 3) uint8 tiles, TILE_SIZE square (smaller
    at the right and bottom edges), row by row. Each lower level is the 2x mean
    of the level just written, read back from `output`. Only one row of tiles is
    computed ahead of the writer, so RAM stays flat whatever the image size.

    `compression` is "jpeg" (quality 90, stored as YCbCr) or a lossless codec
    tifffile writes, such as "zlib".
    """
    if num_threads == 0:
        if hasattr(os, "sched_getaffinity"):
            num_threads = len(os.sched_getaffinity(0))
        else:
            num_threads = multiprocessing.cpu_count()
        logger.info(f"Using {num_threads} worker threads based on available CPUs")

    tile_size = TILE_SIZE
    num_levels = np.ceil(np.log2(max(base_shape) / tile_size)) + 1
    factors = 2 ** np.arange(num_levels)
    shapes = [
        tuple(s) for s in (np.ceil(np.array(base_shape) / factors[:, None])).astype(int)
    ]
    cshapes = [tuple(s) for s in np.ceil(np.divide(shapes, tile_size)).astype(int)]
    logger.info("Pyramid level sizes:")
    for i, shape in enumerate(shapes):
        shape_fmt = "%d x %d" % (shape[1], shape[0])
        ori_size = " (original size)" if i == 0 else ""
        logger.info(f"    Level {i + 1}: {shape_fmt}{ori_size}")

    if compression == "jpeg":
        codec = dict(compression="jpeg", compressionargs={"level": 90})
    else:
        codec = dict(compression=compression, photometric="rgb")

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=num_threads)

    def tiles(level):
        if level == 0:
            yield from tiles0
            return
        tiff_out = tifffile.TiffFile(output, is_ome=False)
        zimg = zarr.open(tiff_out.series[0].aszarr(level=level - 1))
        ts = tile_size * 2

        def tile(coords):
            j, i = coords
            tile = zimg[ts * j : ts * (j + 1), ts * i : ts * (i + 1)]
            tile = skimage.transform.downscale_local_mean(tile, (2, 2, 1))
            tile = np.round(tile).astype(np.uint8)
            return tile

        ch, cw = cshapes[level]
        # one tile row at a time: `pool.map` submits every task up front, so
        # mapping the whole level lets finished tiles pile up in RAM whenever
        # the writer falls behind
        for j in range(ch):
            yield from pool.map(tile, [(j, i) for i in range(cw)])

    def progress(level):
        ch, cw = cshapes[level]
        t = tqdm.tqdm(
            tiles(level),
            desc=f"    Level {level + 1}",
            total=ch * cw,
            unit="tile",
        )
        # Fix issue with tifffile's peek_iterator causing a missed update.
        t.update()
        return iter(t)

    logger.info(f"Writing to {output}")
    with pool, tifffile.TiffWriter(output, ome=False, bigtiff=True) as writer:
        writer.write(
            data=progress(0),
            shape=shapes[0] + (3,),
            subifds=num_levels - 1,
            dtype="uint8",
            tile=(tile_size, tile_size),
            software=software,
            description=ome_xml.encode(),
            metadata=None,
            **codec,
        )
        for level, shape in enumerate(shapes[1:], 1):
            writer.write(
                data=progress(level),
                shape=shape + (3,),
                subfiletype=1,
                dtype="uint8",
                tile=(tile_size, tile_size),
                **codec,
            )
        print()
    logger.info("Done")


def run_batch(csv_path, print_args=True, dryrun=False, **kwargs):
    import csv
    import inspect
    import pprint
    import types

    from fire.parser import DefaultParseValue

    func = compress_rgb

    if print_args:
        _args = [str(vv) for vv in inspect.signature(func).parameters.values()]
        print(f"\nFunction args\n{pprint.pformat(_args, indent=4)}\n")
    _arg_types = inspect.get_annotations(func)
    arg_types = {}
    for k, v in _arg_types.items():
        if isinstance(v, types.UnionType):
            v = v.__args__[0]
        arg_types[k] = v

    with open(csv_path) as f:
        csv_kwargs = [
            {
                kk: arg_types[kk](DefaultParseValue(vv))
                for kk, vv in rr.items()
                if (kk in arg_types) & (vv is not None)
            }
            for rr in csv.DictReader(f)
        ]

    if dryrun:
        for kk in csv_kwargs:
            pprint.pprint({**kwargs, **kk}, sort_dicts=False)
            print()
        return

    for kk in csv_kwargs:
        func(**{**kwargs, **kk})


def main():
    import fire

    fire.Fire({"run": compress_rgb, "run-batch": run_batch})


if __name__ == "__main__":
    import sys

    sys.exit(main())
