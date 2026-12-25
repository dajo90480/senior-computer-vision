"""End-to-end tests for the PNG image processing pipeline."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange
from vision_engineering.image_io import read_image, write_image


@pytest.mark.parametrize(
    (
        "source_pixels",
        "source_format",
        "target_format",
        "expected_pixels",
    ),
    [
        (
            np.array(
                [
                    [[255, 0, 0], [0, 255, 0]],
                    [[0, 0, 255], [12, 34, 56]],
                ],
                dtype=np.uint8,
            ),
            PixelFormat.RGB,
            PixelFormat.BGR,
            np.array(
                [
                    [[0, 0, 255], [0, 255, 0]],
                    [[255, 0, 0], [56, 34, 12]],
                ],
                dtype=np.uint8,
            ),
        ),
        (
            np.array(
                [
                    [[255, 0, 0, 255], [0, 255, 0, 128]],
                    [[0, 0, 255, 64], [12, 34, 56, 0]],
                ],
                dtype=np.uint8,
            ),
            PixelFormat.RGBA,
            PixelFormat.BGRA,
            np.array(
                [
                    [[0, 0, 255, 255], [0, 255, 0, 128]],
                    [[255, 0, 0, 64], [56, 34, 12, 0]],
                ],
                dtype=np.uint8,
            ),
        ),
    ],
    ids=["rgb-pipeline", "rgba-alpha-preservation"],
)
def test_png_pipeline_load_reorder_save_and_reload(
    tmp_path: Path,
    source_pixels: np.ndarray,
    source_format: PixelFormat,
    target_format: PixelFormat,
    expected_pixels: np.ndarray,
) -> None:
    """A PNG survives decoding, channel reordering, and encoding."""

    source_path = tmp_path / "source.png"
    output_path = tmp_path / "processed.png"

    value_range = PixelValueRange(0, 255)

    # Step 1: Create a PNG source image on disk.
    Image.fromarray(source_pixels).save(source_path, format="PNG")

    # Step 2: Decode the PNG into our validated representation.
    frame = read_image(
        source_path,
        value_range=value_range,
    )

    assert isinstance(frame, ImageFrame)
    assert frame.pixel_format is source_format
    assert frame.pixels.dtype == np.uint8

    np.testing.assert_array_equal(frame.pixels, source_pixels)

    # Step 3: Explicitly reorder the channels.
    converted = frame.reorder_channels(target_format)

    assert converted.pixel_format is target_format

    np.testing.assert_array_equal(
        converted.pixels,
        expected_pixels,
    )

    # Step 4: Encode the converted frame as PNG.
    write_image(converted, output_path)

    assert output_path.is_file()
    assert output_path.stat().st_size > 0

    # Step 5: Reload the processed PNG.
    reloaded = read_image(
        output_path,
        value_range=value_range,
    )

    # Step 6: Verify exact pixel-value equality.
    assert reloaded.pixel_format is source_format
    assert reloaded.pixels.dtype == source_pixels.dtype
    assert reloaded.pixels.shape == source_pixels.shape

    np.testing.assert_array_equal(
        reloaded.pixels,
        source_pixels,
    )
