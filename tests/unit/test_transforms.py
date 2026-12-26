"""Tests for deterministic spatial image transformations."""

import numpy as np
import pytest

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange
from vision_engineering.transforms import (
    crop_image,
    flip_horizontal,
    flip_vertical,
    rotate_90_clockwise,
    rotate_90_counterclockwise,
    rotate_180,
)

PIXEL_FORMATS = tuple(PixelFormat)

DTYPES = (
    np.dtype(np.uint8),
    np.dtype(np.uint16),
    np.dtype(np.float32),
)

IMAGE_REPRESENTATIONS = [
    (pixel_format, dtype) for pixel_format in PIXEL_FORMATS for dtype in DTYPES
]


def _make_frame(
    pixel_format: PixelFormat,
    dtype: np.dtype,
    height: int = 4,
    width: int = 5,
) -> ImageFrame:
    """Create a deterministic image containing distinguishable pixel values."""

    channels = {
        PixelFormat.GRAYSCALE: 1,
        PixelFormat.RGB: 3,
        PixelFormat.BGR: 3,
        PixelFormat.RGBA: 4,
        PixelFormat.BGRA: 4,
    }[pixel_format]

    shape = (
        (height, width)
        if pixel_format is PixelFormat.GRAYSCALE
        else (height, width, channels)
    )

    value_count = int(np.prod(shape))
    pixels = np.arange(value_count, dtype=dtype).reshape(shape)

    if dtype == np.dtype(np.float32):
        pixels = (pixels / max(value_count - 1, 1)).astype(
            np.float32,
            copy=False,
        )
        value_range = PixelValueRange(0.0, 1.0)

    else:
        value_range = PixelValueRange(
            0,
            int(np.iinfo(dtype).max),
        )

    return ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )


def _assert_transformation_result(
    source: ImageFrame,
    result: ImageFrame,
    expected_pixels: np.ndarray,
    original_pixels: np.ndarray,
) -> None:
    """Verify transformed pixels and preservation of the ImageFrame contract."""

    assert isinstance(result, ImageFrame)
    assert result.pixel_format is source.pixel_format
    assert result.pixels.dtype == source.pixels.dtype
    assert result.value_range == source.value_range

    assert result.height == expected_pixels.shape[0]
    assert result.width == expected_pixels.shape[1]
    assert result.pixels.shape == expected_pixels.shape

    np.testing.assert_array_equal(
        result.pixels,
        expected_pixels,
    )

    # The source must remain unchanged.
    np.testing.assert_array_equal(
        source.pixels,
        original_pixels,
    )

    # The result must have independent, immutable storage.
    assert not np.shares_memory(source.pixels, result.pixels)
    assert result.pixels.flags.writeable is False


@pytest.mark.parametrize(
    ("pixel_format", "dtype"),
    IMAGE_REPRESENTATIONS,
    ids=[
        f"{pixel_format.value}-{dtype.name}"
        for pixel_format, dtype in IMAGE_REPRESENTATIONS
    ],
)
def test_crop_image_preserves_pixels_and_metadata(
    pixel_format: PixelFormat,
    dtype: np.dtype,
) -> None:
    """Cropping preserves the image contract across formats and data types."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    # NumPy integer scalars must be accepted as crop arguments.
    result = crop_image(
        frame,
        x=np.int16(2),
        y=np.int32(1),
        width=np.int64(3),
        height=np.int32(3),
    )

    expected_pixels = original_pixels[1:4, 2:5]

    _assert_transformation_result(
        frame,
        result,
        expected_pixels,
        original_pixels,
    )


@pytest.mark.parametrize(
    ("argument", "invalid_value"),
    [
        ("x", 1.5),
        ("y", 1.5),
        ("width", 2.5),
        ("height", 2.5),
        ("x", True),
        ("y", np.bool_(False)),
        ("width", True),
        ("height", np.bool_(True)),
        ("x", "1"),
        ("width", "2"),
    ],
    ids=[
        "float-x",
        "float-y",
        "float-width",
        "float-height",
        "boolean-x",
        "numpy-boolean-y",
        "boolean-width",
        "numpy-boolean-height",
        "string-x",
        "string-width",
    ],
)
def test_crop_image_rejects_invalid_argument_types(
    argument: str,
    invalid_value: object,
) -> None:
    """Crop arguments must be integers and cannot be booleans."""

    frame = _make_frame(PixelFormat.RGB, np.dtype(np.uint8))

    arguments = {
        "x": 1,
        "y": 1,
        "width": 2,
        "height": 2,
    }
    arguments[argument] = invalid_value

    with pytest.raises(TypeError):
        crop_image(frame, **arguments)


@pytest.mark.parametrize(
    ("x", "y", "width", "height"),
    [
        (-1, 0, 2, 2),
        (0, -1, 2, 2),
        (0, 0, 0, 2),
        (0, 0, 2, 0),
        (0, 0, -1, 2),
        (0, 0, 2, -1),
    ],
    ids=[
        "negative-x",
        "negative-y",
        "zero-width",
        "zero-height",
        "negative-width",
        "negative-height",
    ],
)
def test_crop_image_rejects_negative_coordinates_and_invalid_dimensions(
    x: int, y: int, width: int, height: int
) -> None:
    """Crop coordinates and dimensions must satisfy their boundary contract."""

    frame = _make_frame(PixelFormat.RGB, np.dtype(np.uint8))

    with pytest.raises(ValueError):
        crop_image(frame, x, y, width, height)


@pytest.mark.parametrize(
    ("x", "y", "width", "height"),
    [
        (4, 0, 2, 1),
        (0, 3, 1, 2),
        (5, 0, 1, 1),
        (0, 4, 1, 1),
    ],
    ids=[
        "exceeds-right-boundary",
        "exceeds-bottom-boundary",
        "starts-at-right-boundary",
        "starts-at-bottom-boundary",
    ],
)
def test_crop_image_rejects_out_of_bounds_regions(
    x: int, y: int, width: int, height: int
) -> None:
    """Cropping must not silently clip or pad out-of-bounds regions."""

    frame = _make_frame(PixelFormat.RGB, np.dtype(np.uint8))

    with pytest.raises(ValueError):
        crop_image(frame, x, y, width, height)


def test_crop_image_rejects_invalid_frame() -> None:
    """Cropping requires an ImageFrame instance."""
    with pytest.raises(TypeError):
        crop_image(object(), 0, 0, 1, 1)


@pytest.mark.parametrize(
    ("transform", "axis"),
    [
        pytest.param(flip_horizontal, 1, id="horizontal"),
        pytest.param(flip_vertical, 0, id="vertical"),
    ],
)
@pytest.mark.parametrize(
    ("pixel_format", "dtype"),
    IMAGE_REPRESENTATIONS,
    ids=[
        f"{pixel_format.value}-{dtype.name}"
        for pixel_format, dtype in IMAGE_REPRESENTATIONS
    ],
)
def test_flipping_preserves_pixels_and_metadata(
    transform,
    axis: int,
    pixel_format: PixelFormat,
    dtype: np.dtype,
) -> None:
    """Horizontal and vertical flips preserve the ImageFrame contract."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    result = transform(frame)
    expected_pixels = np.flip(original_pixels, axis=axis)

    _assert_transformation_result(
        frame,
        result,
        expected_pixels,
        original_pixels,
    )


@pytest.mark.parametrize(
    ("transform", "rotation_k"),
    [
        pytest.param(rotate_90_clockwise, 3, id="90-clockwise"),
        pytest.param(rotate_180, 2, id="180-degrees"),
        pytest.param(rotate_90_counterclockwise, 1, id="90-counterclockwise"),
    ],
)
@pytest.mark.parametrize(
    ("pixel_format", "dtype"),
    IMAGE_REPRESENTATIONS,
    ids=[
        f"{pixel_format.value}-{dtype.name}"
        for pixel_format, dtype in IMAGE_REPRESENTATIONS
    ],
)
def test_rotation_preserves_pixels_and_metadata(
    transform, rotation_k: int, pixel_format: PixelFormat, dtype: np.dtype
) -> None:
    """Right-angle rotations preserve image values and representation metadata."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    result = transform(frame)
    expected_pixels = np.rot90(original_pixels, k=rotation_k)

    _assert_transformation_result(frame, result, expected_pixels, original_pixels)


@pytest.mark.parametrize(
    "transform",
    [
        flip_horizontal,
        flip_vertical,
        rotate_90_clockwise,
        rotate_180,
        rotate_90_counterclockwise,
    ],
    ids=[
        "horizontal-flip",
        "vertical-flip",
        "clockwise-rotation",
        "180-degree-rotation",
        "counterclockwise-rotation",
    ],
)
def test_spatial_transformations_reject_invalid_frames(transform) -> None:
    """Spatial transformations require validated ImageFrame inputs."""

    with pytest.raises(TypeError):
        transform(object())


@pytest.mark.parametrize(
    ("transform", "expected_pixels"),
    [
        pytest.param(
            rotate_90_clockwise,
            np.array(
                [
                    [4, 1],
                    [5, 2],
                    [6, 3],
                ],
                dtype=np.uint8,
            ),
            id="clockwise-orientation",
        ),
        pytest.param(
            rotate_180,
            np.array(
                [
                    [6, 5, 4],
                    [3, 2, 1],
                ],
                dtype=np.uint8,
            ),
            id="180-degree-orientation",
        ),
        pytest.param(
            rotate_90_counterclockwise,
            np.array(
                [
                    [3, 6],
                    [2, 5],
                    [1, 4],
                ],
                dtype=np.uint8,
            ),
            id="counterclockwise-orientation",
        ),
    ],
)
def test_rotation_matches_explicit_pixel_orientation(
    transform,
    expected_pixels: np.ndarray,
) -> None:
    """Rotations follow the documented clockwise and counterclockwise directions."""

    source_pixels = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
        ],
        dtype=np.uint8,
    )

    frame = ImageFrame(
        pixels=source_pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 6),
    )

    result = transform(frame)

    np.testing.assert_array_equal(
        result.pixels,
        expected_pixels,
    )
