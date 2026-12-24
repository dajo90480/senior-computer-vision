"""Tests for the computer vision image representation contract."""

import numpy as np
import pytest

from vision_engineering.image import ColorSpace, ImageFrame, PixelValueRange


@pytest.mark.parametrize(
    ("pixels", "color_space", "value_range"),
    [
        (
            np.zeros((4, 5), dtype=np.uint8),
            ColorSpace.GRAYSCALE,
            PixelValueRange(0, 255),
        ),
        (
            np.zeros((4, 5, 3), dtype=np.uint8),
            ColorSpace.RGB,
            PixelValueRange(0, 255),
        ),
        (
            np.zeros((4, 5, 4), dtype=np.uint16),
            ColorSpace.RGBA,
            PixelValueRange(0, 4095),
        ),
        (
            np.zeros((4, 5, 3), dtype=np.float32),
            ColorSpace.RGB,
            PixelValueRange(0.0, 1.0),
        ),
    ],
    ids=["grayscale-uint8", "rgb-uint8", "rgba-uint16", "rgb-float32"],
)
def test_image_frame_accepts_valid_representations(
    pixels: np.ndarray,
    color_space: ColorSpace,
    value_range: PixelValueRange,
) -> None:
    """Supported image representations are accepted without conversion."""

    frame = ImageFrame(
        pixels=pixels,
        color_space=color_space,
        value_range=value_range,
    )

    assert frame.pixels.shape == pixels.shape
    assert frame.pixels.dtype == pixels.dtype
    assert frame.color_space is color_space
    assert frame.value_range == value_range
    assert frame.height == pixels.shape[0]
    assert frame.width == pixels.shape[1]


def test_image_frame_rejects_non_numpy_input() -> None:
    """ImageFrame requires an explicit NumPy array."""

    with pytest.raises(TypeError, match="NumPy ndarray"):
        ImageFrame(
            pixels=[[0, 1], [2, 3]],
            color_space=ColorSpace.GRAYSCALE,
            value_range=PixelValueRange(0, 255),
        )


@pytest.mark.parametrize(
    ("shape", "color_space"),
    [
        ((0, 5), ColorSpace.GRAYSCALE),
        ((5, 0), ColorSpace.GRAYSCALE),
        ((0, 5, 3), ColorSpace.RGB),
        ((5, 0, 3), ColorSpace.RGB),
    ],
    ids=["zero-height-gray", "zero-width-gray", "zero-height-rgb", "zero-width-rgb"],
)
def test_image_frame_rejects_non_positive_dimensions(
    shape: tuple[int, ...],
    color_space: ColorSpace,
) -> None:
    """Image dimensions must be positive."""

    with pytest.raises(ValueError, match="positive"):
        ImageFrame(
            pixels=np.zeros(shape, dtype=np.uint8),
            color_space=color_space,
            value_range=PixelValueRange(0, 255),
        )


@pytest.mark.parametrize(
    ("pixels", "color_space"),
    [
        (np.zeros((4, 5, 1), dtype=np.uint8), ColorSpace.GRAYSCALE),
        (np.zeros((4, 5), dtype=np.uint8), ColorSpace.RGB),
        (np.zeros((4, 5, 4), dtype=np.uint8), ColorSpace.RGB),
        (np.zeros((4, 5, 3), dtype=np.uint8), ColorSpace.RGBA),
    ],
    ids=["grayscale-3d", "rgb-2d", "rgb-four-channels", "rgba-three-channels"],
)
def test_image_frame_rejects_incorrect_channel_layout(
    pixels: np.ndarray,
    color_space: ColorSpace,
) -> None:
    """Image dimensions and channel counts must match the color space."""

    with pytest.raises(ValueError, match="layout|channels"):
        ImageFrame(
            pixels=pixels,
            color_space=color_space,
            value_range=PixelValueRange(0, 255),
        )


@pytest.mark.parametrize(
    "dtype",
    [np.float64, np.int16, np.int8, np.bool_],
)
def test_image_frame_rejects_unsupported_dtypes(dtype: type) -> None:
    """Only explicitly supported pixel data types are accepted."""

    with pytest.raises(TypeError, match="dtype"):
        ImageFrame(
            pixels=np.zeros((4, 5), dtype=dtype),
            color_space=ColorSpace.GRAYSCALE,
            value_range=PixelValueRange(0, 255),
        )


def test_image_frame_rejects_pixels_outside_declared_range() -> None:
    """Pixel values must remain within the declared numerical range."""

    pixels = np.array([[0, 100], [200, 250]], dtype=np.uint8)

    with pytest.raises(ValueError, match="declared value range"):
        ImageFrame(
            pixels=pixels,
            color_space=ColorSpace.GRAYSCALE,
            value_range=PixelValueRange(0, 200),
        )


def test_image_frame_rejects_range_outside_dtype_limits() -> None:
    """Declared integer ranges cannot exceed their storage dtype limits."""

    with pytest.raises(ValueError, match="dtype limits"):
        ImageFrame(
            pixels=np.zeros((4, 5), dtype=np.uint8),
            color_space=ColorSpace.GRAYSCALE,
            value_range=PixelValueRange(0, 256),
        )


def test_image_frame_accepts_reduced_uint16_sensor_range() -> None:
    """A uint16 image may use a declared sensor range below 65535."""

    pixels = np.full((4, 5), 4095, dtype=np.uint16)

    frame = ImageFrame(
        pixels=pixels,
        color_space=ColorSpace.GRAYSCALE,
        value_range=PixelValueRange(0, 4095),
    )

    assert frame.value_range.maximum == 4095
    assert frame.pixels.max() == 4095


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_image_frame_rejects_non_finite_float_values(
    invalid_value: float,
) -> None:
    """Floating-point images cannot contain NaN or infinity."""

    pixels = np.zeros((4, 5), dtype=np.float32)
    pixels[0, 0] = invalid_value

    with pytest.raises(ValueError, match="finite"):
        ImageFrame(
            pixels=pixels,
            color_space=ColorSpace.GRAYSCALE,
            value_range=PixelValueRange(0.0, 1.0),
        )


def test_image_frame_does_not_share_mutable_input_memory() -> None:
    """Changes to the original array cannot modify the constructed frame."""

    pixels = np.zeros((4, 5), dtype=np.uint8)

    frame = ImageFrame(
        pixels=pixels,
        color_space=ColorSpace.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    pixels[0, 0] = 255

    assert frame.pixels[0, 0] == 0


def test_image_frame_exposes_read_only_pixels() -> None:
    """Consumers cannot directly modify the frame's image data."""

    frame = ImageFrame(
        pixels=np.zeros((4, 5), dtype=np.uint8),
        color_space=ColorSpace.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    assert frame.pixels.flags.writeable is False

    with pytest.raises(ValueError):
        frame.pixels[0, 0] = 255


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (1, 1),
        (2, 1),
    ],
    ids=["equal-boundaries", "reversed-boundaries"],
)
def test_pixel_value_range_rejects_invalid_boundaries(
    minimum: int,
    maximum: int,
) -> None:
    """A numerical range must have strictly increasing boundaries."""

    with pytest.raises(ValueError, match="minimum must be smaller"):
        PixelValueRange(minimum, maximum)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (True, 1),
        (0, False),
        (np.bool_(True), 1),
        (0, "1"),
    ],
    ids=["boolean-minimum", "boolean-maximum", "numpy-boolean", "string-maximum"],
)
def test_pixel_value_range_rejects_non_numeric_boundaries(
    minimum: object,
    maximum: object,
) -> None:
    """Boolean and non-numeric boundaries are not valid pixel ranges."""

    with pytest.raises(TypeError, match="real numeric"):
        PixelValueRange(minimum, maximum)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (np.nan, 1.0),
        (0.0, np.inf),
        (-np.inf, 1.0),
    ],
    ids=["nan-minimum", "infinite-maximum", "negative-infinite-minimum"],
)
def test_pixel_value_range_rejects_non_finite_boundaries(
    minimum: float,
    maximum: float,
) -> None:
    """Pixel value range boundaries must be finite."""

    with pytest.raises(ValueError, match="finite"):
        PixelValueRange(minimum, maximum)


@pytest.mark.parametrize(
    ("color_space", "value_range", "expected_message"),
    [
        ("rgb", PixelValueRange(0, 255), "color_space"),
        (ColorSpace.RGB, (0, 255), "value_range"),
    ],
)
def test_image_frame_rejects_invalid_metadata_types(
    color_space: object,
    value_range: object,
    expected_message: str,
) -> None:
    """ImageFrame rejects metadata that violates its public contract."""

    with pytest.raises(TypeError, match=expected_message):
        ImageFrame(
            pixels=np.zeros((4, 5, 3), dtype=np.uint8),
            color_space=color_space,
            value_range=value_range,
        )


def test_image_frame_prevents_reenabling_pixel_writes() -> None:
    """The underlying image storage cannot be made writable."""

    frame = ImageFrame(
        pixels=np.zeros((4, 5), dtype=np.uint8),
        color_space=ColorSpace.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    with pytest.raises(ValueError):
        frame.pixels.base.setflags(write=True)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (0, 10**1000),
        (-(10**1000), 1),
    ],
    ids=["large-maximum", "large-negative-minimum"],
)
def test_pixel_value_range_accepts_arbitrary_precision_integers(
    minimum: int,
    maximum: int,
) -> None:
    """Python integer boundaries remain valid regardless of magnitude."""

    value_range = PixelValueRange(minimum, maximum)

    assert value_range.minimum == minimum
    assert value_range.maximum == maximum


def test_image_frame_rejects_integer_range_exceeding_dtype_limits() -> None:
    """Large integer ranges are rejected against the image storage dtype."""

    value_range = PixelValueRange(0, 10**1000)

    with pytest.raises(ValueError, match="dtype limits"):
        ImageFrame(
            pixels=np.zeros((4, 5), dtype=np.uint8),
            color_space=ColorSpace.GRAYSCALE,
            value_range=value_range,
        )


@pytest.mark.parametrize(
    ("dtype", "value_range"),
    [
        (np.uint16, PixelValueRange(-1, 4095)),
        (
            np.float32,
            PixelValueRange(
                0.0,
                float(np.finfo(np.float32).max) * 2,
            ),
        ),
        (
            np.float32,
            PixelValueRange(
                float(np.finfo(np.float32).min) * 2,
                0.0,
            ),
        ),
    ],
    ids=[
        "uint16-negative-range",
        "float32-excessive-maximum",
        "float32-excessive-minimum",
    ],
)
def test_image_frame_rejects_ranges_outside_dtype_limits(
    dtype: type,
    value_range: PixelValueRange,
) -> None:
    """Declared numerical ranges must fit the storage data type."""

    with pytest.raises(ValueError, match="dtype limits"):
        ImageFrame(
            pixels=np.zeros((4, 5), dtype=dtype),
            color_space=ColorSpace.GRAYSCALE,
            value_range=value_range,
        )


def test_image_frame_public_pixels_cannot_be_made_writable() -> None:
    """The public pixels view cannot have write access re-enabled."""

    frame = ImageFrame(
        pixels=np.zeros((4, 5), dtype=np.uint8),
        color_space=ColorSpace.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    with pytest.raises(ValueError):
        frame.pixels.setflags(write=True)
