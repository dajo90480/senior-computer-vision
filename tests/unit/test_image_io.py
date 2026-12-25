"""Tests for still-image file decoding and interoperability."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange
from vision_engineering.image_io import (
    ImageDecodeError,
    UnsupportedImageEncodingError,
    UnsupportedImageFormatError,
    UnsupportedImageFrameCountError,
    UnsupportedImageModeError,
    read_image,
    write_image,
)


@pytest.mark.parametrize(
    ("pixels", "pixel_format", "value_range"),
    [
        (
            np.array([[0, 64, 128], [192, 240, 255]], dtype=np.uint8),
            PixelFormat.GRAYSCALE,
            PixelValueRange(0, 255),
        ),
        (
            np.array(
                [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [100, 150, 200]]],
                dtype=np.uint8,
            ),
            PixelFormat.RGB,
            PixelValueRange(0, 255),
        ),
        (
            np.array(
                [
                    [[255, 0, 0, 255], [0, 255, 0, 128]],
                    [[0, 0, 255, 64], [100, 150, 200, 0]],
                ],
                dtype=np.uint8,
            ),
            PixelFormat.RGBA,
            PixelValueRange(0, 255),
        ),
        (
            np.array(
                [[0, 1024, 2048], [3072, 4095, 65535]],
                dtype=np.uint16,
            ),
            PixelFormat.GRAYSCALE,
            PixelValueRange(0, 65535),
        ),
    ],
    ids=[
        "grayscale-uint8",
        "rgb-uint8",
        "rgba-uint8",
        "grayscale-uint16",
    ],
)
def test_read_image_decodes_supported_png_modes(
    tmp_path: Path,
    pixels: np.ndarray,
    pixel_format: PixelFormat,
    value_range: PixelValueRange,
) -> None:
    """Supported PNG modes decode without changing pixel values or dtype."""

    image_path = tmp_path / "source.png"
    Image.fromarray(pixels).save(image_path, format="PNG")

    frame = read_image(image_path, value_range=value_range)

    assert isinstance(frame, ImageFrame)
    assert frame.pixel_format is pixel_format
    assert frame.pixels.dtype == pixels.dtype
    assert frame.pixels.shape == pixels.shape
    assert frame.value_range == value_range
    assert frame.height == pixels.shape[0]
    assert frame.width == pixels.shape[1]

    np.testing.assert_array_equal(frame.pixels, pixels)


@pytest.mark.parametrize(
    "mode",
    ["1", "P"],
    ids=["one-bit-grayscale", "palette"],
)
def test_read_image_rejects_unsupported_modes(
    tmp_path: Path,
    mode: str,
) -> None:
    """Unsupported Pillow image modes are rejected without conversion."""

    image_path = tmp_path / "unsupported.png"

    image = Image.new(mode, (2, 2))

    if mode == "P":
        image.putpalette([0, 0, 0, 255, 0, 0] + [0, 0, 0] * 254)

    image.save(image_path, format="PNG")

    with pytest.raises(UnsupportedImageModeError):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 255),
        )


def test_read_image_rejects_non_png_formats(
    tmp_path: Path,
) -> None:
    """The initial decoder accepts PNG rather than other image formats."""

    image_path = tmp_path / "source.jpg"
    Image.new("RGB", (4, 3), color=(100, 150, 200)).save(image_path, format="JPEG")

    with pytest.raises(UnsupportedImageFormatError):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 255),
        )


def test_read_image_rejects_multiframe_png(
    tmp_path: Path,
) -> None:
    """Multiframe PNG images are rejected until frame selection is supported."""

    image_path = tmp_path / "animated.png"

    first_frame = Image.new("RGB", (2, 2), color=(255, 0, 0))
    second_frame = Image.new("RGB", (2, 2), color=(0, 0, 255))

    first_frame.save(
        image_path,
        format="PNG",
        save_all=True,
        append_images=[second_frame],
        duration=100,
        loop=0,
    )

    with pytest.raises(UnsupportedImageFrameCountError):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 255),
        )


def test_read_image_rejects_corrupted_image(
    tmp_path: Path,
) -> None:
    """Corrupted or unidentified image contents produce a decoding error."""

    image_path = tmp_path / "corrupted.png"
    image_path.write_bytes(b"This is not a valid PNG image.")

    with pytest.raises(ImageDecodeError):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 255),
        )


def test_read_image_preserves_filesystem_errors(
    tmp_path: Path,
) -> None:
    """Missing files retain their original filesystem exception."""

    image_path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 255),
        )


def test_read_image_enforces_declared_value_range(
    tmp_path: Path,
) -> None:
    """Decoded pixels must satisfy the caller's declared numerical range."""

    pixels = np.array(
        [[0, 100], [200, 255]],
        dtype=np.uint8,
    )

    image_path = tmp_path / "range-test.png"
    Image.fromarray(pixels).save(image_path, format="PNG")

    with pytest.raises(ValueError, match="declared value range."):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 200),
        )


def test_read_image_accepts_string_paths(
    tmp_path: Path,
) -> None:
    """The public decoding interface accepts filesystem string paths."""

    pixels = np.array([[0, 128], [192, 255]], dtype=np.uint8)

    image_path = tmp_path / "string-path.png"
    Image.fromarray(pixels).save(image_path, format="PNG")

    frame = read_image(
        str(image_path),
        value_range=PixelValueRange(0, 255),
    )

    np.testing.assert_array_equal(frame.pixels, pixels)


def test_read_image_rejects_truncated_png(
    tmp_path: Path,
) -> None:
    """A recognized PNG with truncated image data raises a decoding error."""

    image_path = tmp_path / "truncated.png"

    Image.new("RGB", (32, 32), color=(100, 150, 200)).save(
        image_path,
        format="PNG",
    )

    original_data = image_path.read_bytes()
    image_path.write_bytes(original_data[:40])

    with pytest.raises(ImageDecodeError):
        read_image(
            image_path,
            value_range=PixelValueRange(0, 255),
        )


@pytest.mark.parametrize(
    (
        "pixels",
        "pixel_format",
        "value_range",
        "expected_format",
        "expected_pixels",
    ),
    [
        (
            np.array([[0, 64, 128], [192, 240, 255]], dtype=np.uint8),
            PixelFormat.GRAYSCALE,
            PixelValueRange(0, 255),
            PixelFormat.GRAYSCALE,
            np.array([[0, 64, 128], [192, 240, 255]], dtype=np.uint8),
        ),
        (
            np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8),
            PixelFormat.RGB,
            PixelValueRange(0, 255),
            PixelFormat.RGB,
            np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8),
        ),
        (
            np.array([[[30, 20, 10], [60, 50, 40]]], dtype=np.uint8),
            PixelFormat.BGR,
            PixelValueRange(0, 255),
            PixelFormat.RGB,
            np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8),
        ),
        (
            np.array([[[10, 20, 30, 40]]], dtype=np.uint8),
            PixelFormat.RGBA,
            PixelValueRange(0, 255),
            PixelFormat.RGBA,
            np.array([[[10, 20, 30, 40]]], dtype=np.uint8),
        ),
        (
            np.array([[[30, 20, 10, 40]]], dtype=np.uint8),
            PixelFormat.BGRA,
            PixelValueRange(0, 255),
            PixelFormat.RGBA,
            np.array([[[10, 20, 30, 40]]], dtype=np.uint8),
        ),
        (
            np.array([[0, 1024, 2048], [4095, 50000, 65535]], dtype=np.uint16),
            PixelFormat.GRAYSCALE,
            PixelValueRange(0, 65535),
            PixelFormat.GRAYSCALE,
            np.array([[0, 1024, 2048], [4095, 50000, 65535]], dtype=np.uint16),
        ),
    ],
    ids=[
        "grayscale-uint8",
        "rgb-uint8",
        "bgr-uint8",
        "rgba-uint8",
        "bgra-uint8",
        "grayscale-uint16",
    ],
)
def test_write_image_preserves_png_pixel_values(
    tmp_path: Path,
    pixels: np.ndarray,
    pixel_format: PixelFormat,
    value_range: PixelValueRange,
    expected_format: PixelFormat,
    expected_pixels: np.ndarray,
) -> None:
    """PNG encoding and decoding preserve supported image pixel values."""

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    image_path = tmp_path / "round-trip.png"

    write_image(frame, image_path)

    decoded = read_image(
        image_path,
        value_range=value_range,
    )

    assert decoded.pixel_format is expected_format
    assert decoded.pixels.dtype == expected_pixels.dtype
    assert decoded.pixels.shape == expected_pixels.shape

    np.testing.assert_array_equal(
        decoded.pixels,
        expected_pixels,
    )


@pytest.mark.parametrize(
    ("pixels", "pixel_format", "value_range"),
    [
        (
            np.zeros((4, 5), dtype=np.float32),
            PixelFormat.GRAYSCALE,
            PixelValueRange(0.0, 1.0),
        ),
        (
            np.zeros((4, 5, 3), dtype=np.uint16),
            PixelFormat.RGB,
            PixelValueRange(0, 4095),
        ),
    ],
    ids=["float32-grayscale", "uint16-rgb"],
)
def test_write_image_rejects_unsupported_encoding_combinations(
    tmp_path: Path,
    pixels: np.ndarray,
    pixel_format: PixelFormat,
    value_range: PixelValueRange,
) -> None:
    """Unsupported dtype and pixel-format combinations are rejected."""

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    image_path = tmp_path / "unsupported.png"

    with pytest.raises(UnsupportedImageEncodingError):
        write_image(frame, image_path)

    assert not image_path.exists()


def test_write_image_rejects_non_png_extension(
    tmp_path: Path,
) -> None:
    """The initial encoder only accepts PNG output paths."""

    frame = ImageFrame(
        pixels=np.zeros((4, 5, 3), dtype=np.uint8),
        pixel_format=PixelFormat.RGB,
        value_range=PixelValueRange(0, 255),
    )

    image_path = tmp_path / "output.jpg"

    with pytest.raises(UnsupportedImageFormatError):
        write_image(frame, image_path)

    assert not image_path.exists()


def test_write_image_rejects_invalid_frame_type(
    tmp_path: Path,
) -> None:
    """The encoder requires a validated ImageFrame."""

    with pytest.raises(TypeError, match="ImageFrame"):
        write_image(object(), tmp_path / "output.png")


def test_write_image_preserves_filesystem_errors(
    tmp_path: Path,
) -> None:
    """Missing output directories preserve filesystem exceptions."""

    frame = ImageFrame(
        pixels=np.zeros((4, 5), dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    image_path = tmp_path / "missing-directory" / "output.png"

    with pytest.raises(FileNotFoundError):
        write_image(frame, image_path)
