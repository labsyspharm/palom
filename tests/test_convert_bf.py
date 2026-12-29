"""convert_bf keeps the pixel size (and, lossless, every pixel); compress_rgb
still works now that the two share `write_rgb_pyramid`."""

import re

import numpy as np
import pytest
import tifffile

from palom.cli import compress_rgb_jpeg, convert_bf

PX = 0.2292


@pytest.fixture
def rgb():
    # 2500 x 3000 -> 3 tiles x 3 tiles at level 0, 3 pyramid levels, ragged edges
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (2500, 3000, 3), dtype=np.uint8)


def _px_size(path):
    xml = tifffile.TiffFile(path).ome_metadata
    return [float(v) for v in re.findall(r'PhysicalSize[XY]="([^"]+)"', xml)]


def _source(tmp_path, rgb, px=PX):
    p = tmp_path / "src.ome.tif"
    md = {"axes": "YXS"}
    if px:
        md.update(PhysicalSizeX=px, PhysicalSizeY=px)
    tifffile.imwrite(p, rgb, photometric="rgb", tile=(256, 256), metadata=md)
    return p


@pytest.mark.parametrize("compression", ["zlib", "jpeg"])
def test_convert_keeps_pixel_size(tmp_path, rgb, compression):
    out = tmp_path / "out.ome.tif"
    convert_bf.convert_bf(_source(tmp_path, rgb), out, compression=compression)
    with tifffile.TiffFile(out) as t:
        s = t.series[0]
        assert s.axes == "YXS" and s.shape == rgb.shape and len(s.levels) == 3
        tag = {"zlib": "ADOBE_DEFLATE", "jpeg": "JPEG"}[compression]
        assert t.pages[0].compression.name == tag
        if compression == "zlib":
            np.testing.assert_array_equal(s.asarray(), rgb)
    assert _px_size(out) == [PX, PX]


def test_convert_from_level_1(tmp_path, rgb):
    full, half = tmp_path / "full.ome.tif", tmp_path / "half.ome.tif"
    convert_bf.convert_bf(_source(tmp_path, rgb), full, compression="zlib")
    convert_bf.convert_bf(full, half, compression="zlib", level=1)
    with tifffile.TiffFile(half) as h, tifffile.TiffFile(full) as f:
        np.testing.assert_array_equal(h.series[0].asarray(), f.series[0].levels[1].asarray())
    assert _px_size(half) == [2 * PX, 2 * PX]


def test_convert_refuses_missing_pixel_size(tmp_path, rgb):
    with pytest.raises(RuntimeError):
        convert_bf.convert_bf(_source(tmp_path, rgb, px=None), tmp_path / "o.ome.tif")


def test_compress_rgb_still_works(tmp_path, rgb):
    src = tmp_path / "planar.ome.tif"
    tifffile.imwrite(
        src, np.moveaxis(rgb, -1, 0), photometric="rgb", planarconfig="separate",
        tile=(256, 256), metadata={"axes": "SYX", "PhysicalSizeX": PX, "PhysicalSizeY": PX},
    )
    out = tmp_path / "out.ome.tif"
    compress_rgb_jpeg.compress_rgb(src, out)
    with tifffile.TiffFile(out) as t:
        assert t.series[0].shape == rgb.shape and len(t.series[0].levels) == 3
        assert t.pages[0].compression.name == "JPEG"
    assert _px_size(out) == [PX, PX]
