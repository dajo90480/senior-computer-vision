"""Tests for deterministic intensity and photometric transformations."""

from collections.abc import Callable
from numbers import Real

import numpy as np
import pytest

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange
from vision_engineering.photometric import (
    adjust_brightness,
    adjust_contrast,
    adjust_gamma,
    invert_intensity,
    rescale_intensity,
    threshold_image,
)


def _make_frame(
    pixel_format: PixelFormat,
    dtype: type,
) -> ImageFrame:
    """Create a deterministic image for photometric transformation tests."""

    channel_counts = {
        PixelFormat.GRAYSCALE: 1,
        PixelFormat.RGB: 3,
        PixelFormat.BGR: 3,
        PixelFormat.RGBA: 4,
        PixelFormat.BGRA: 4,
    }

    channels = channel_counts[pixel_format]
    shape = (3, 4) if pixel_format is PixelFormat.GRAYSCALE else (3, 4, channels)

    pixel_count = int(np.prod(shape))

    if dtype is np.float32:
        pixels = np.linspace(
            0.0,
            1.0,
            num=pixel_count,
            dtype=np.float32,
        ).reshape(shape)

        value_range = PixelValueRange(0.0, 1.0)

    elif dtype is np.uint8:
        pixels = np.arange(
            pixel_count,
            dtype=np.uint8,
        ).reshape(shape)

        value_range = PixelValueRange(0, 255)

    elif dtype is np.uint16:
        pixels = np.arange(
            pixel_count,
            dtype=np.uint16,
        ).reshape(shape)

        value_range = PixelValueRange(0, 65535)

    else:
        raise TypeError(f"Unsupported test dtype: {dtype}.")

    return ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )


def _assert_output_contract(
    source: ImageFrame,
    result: ImageFrame,
    original_pixels: np.ndarray,
) -> None:
    """Verify representation, ownership, immutability, and range invariants."""

    assert isinstance(result, ImageFrame)
    assert result is not source

    assert result.pixel_format is source.pixel_format
    assert result.pixels.dtype == source.pixels.dtype
    assert result.value_range == source.value_range
    assert result.pixels.shape == source.pixels.shape

    np.testing.assert_array_equal(
        source.pixels,
        original_pixels,
    )

    assert not np.shares_memory(result.pixels, source.pixels)
    assert not result.pixels.flags.writeable

    with pytest.raises(ValueError):
        result.pixels.setflags(write=True)

    assert np.isfinite(result.pixels).all()

    assert np.all(result.pixels >= source.value_range.minimum)
    assert np.all(result.pixels <= source.value_range.maximum)


# ---------------------------------------------------------------------------
# Brightness adjustment
# ---------------------------------------------------------------------------


def test_adjust_brightness_adds_positive_offset() -> None:
    """A positive brightness offset increases intensity values."""

    frame = ImageFrame(
        pixels=np.array(
            [[10, 50, 100]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    original_pixels = frame.pixels.copy()

    result = adjust_brightness(frame, offset=20)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[30, 70, 120]], dtype=np.uint8),
    )

    _assert_output_contract(frame, result, original_pixels)


def test_adjust_brightness_adds_negative_offset() -> None:
    """A negative brightness offset decreases intensity values."""

    frame = ImageFrame(
        pixels=np.array(
            [[20, 80, 180]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_brightness(frame, offset=-10)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[10, 70, 170]], dtype=np.uint8),
    )


def test_adjust_brightness_saturates_at_declared_maximum() -> None:
    """Brightness adjustment clips values above the declared maximum."""

    frame = ImageFrame(
        pixels=np.array(
            [[200, 245, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_brightness(frame, offset=20)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[220, 255, 255]], dtype=np.uint8),
    )


def test_adjust_brightness_saturates_at_declared_minimum() -> None:
    """Brightness adjustment clips values below the declared minimum."""

    frame = ImageFrame(
        pixels=np.array(
            [[10, 30, 50]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10, 210),
    )

    result = adjust_brightness(frame, offset=-40)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[10, 10, 10]], dtype=np.uint8),
    )


def test_adjust_brightness_uses_float64_arithmetic_and_preserves_float32() -> None:
    """Fractional brightness offsets are supported for float32 images."""

    frame = ImageFrame(
        pixels=np.array(
            [[0.1, 0.4, 0.8]],
            dtype=np.float32,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.0, 1.0),
    )

    result = adjust_brightness(frame, offset=0.125)

    np.testing.assert_allclose(
        result.pixels,
        np.array([[0.225, 0.525, 0.925]], dtype=np.float32),
        rtol=1e-6,
        atol=1e-7,
    )

    assert result.pixels.dtype == np.float32


def test_adjust_brightness_uses_round_to_nearest_ties_to_even() -> None:
    """Integer brightness conversion uses ties-to-even rounding."""

    frame = ImageFrame(
        pixels=np.array(
            [[10, 11, 12, 13]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_brightness(frame, offset=0.5)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[10, 12, 12, 14]], dtype=np.uint8),
    )


def test_adjust_brightness_zero_offset_preserves_exact_pixels_and_ownership() -> None:
    """A zero offset returns an independent exact copy."""

    frame = _make_frame(PixelFormat.RGB, np.float32)
    original_pixels = frame.pixels.copy()

    result = adjust_brightness(frame, offset=0)

    np.testing.assert_array_equal(result.pixels, original_pixels)

    _assert_output_contract(frame, result, original_pixels)


@pytest.mark.parametrize("pixel_format", list(PixelFormat))
@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_adjust_brightness_supports_all_image_representations(
    pixel_format: PixelFormat,
    dtype: type,
) -> None:
    """Brightness adjustment preserves every supported image representation."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    offset = 8.0 if dtype is not np.float32 else 0.125

    result = adjust_brightness(frame, offset=offset)

    expected = original_pixels.astype(np.float64) + offset

    expected = np.clip(
        expected,
        frame.value_range.minimum,
        frame.value_range.maximum,
    )

    if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
        expected[..., 3] = original_pixels[..., 3]

    if dtype in (np.uint8, np.uint16):
        expected = np.rint(expected).astype(dtype)
    else:
        expected = expected.astype(np.float32)

    np.testing.assert_array_equal(result.pixels, expected)

    _assert_output_contract(frame, result, original_pixels)


@pytest.mark.parametrize(
    ("pixel_format", "dtype"),
    [
        (PixelFormat.RGBA, np.uint8),
        (PixelFormat.RGBA, np.uint16),
        (PixelFormat.RGBA, np.float32),
        (PixelFormat.BGRA, np.uint8),
        (PixelFormat.BGRA, np.uint16),
        (PixelFormat.BGRA, np.float32),
    ],
    ids=[
        "rgba-uint8",
        "rgba-uint16",
        "rgba-float32",
        "bgra-uint8",
        "bgra-uint16",
        "bgra-float32",
    ],
)
def test_adjust_brightness_preserves_alpha_exactly(
    pixel_format: PixelFormat,
    dtype: type,
) -> None:
    """Brightness adjustment transforms color but preserves alpha."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    result = adjust_brightness(
        frame,
        offset=8.0 if dtype is not np.float32 else 0.125,
    )

    np.testing.assert_array_equal(
        result.pixels[..., 3],
        original_pixels[..., 3],
    )

    np.testing.assert_array_equal(
        frame.pixels,
        original_pixels,
    )


@pytest.mark.parametrize(
    "invalid_offset",
    [
        True,
        False,
        np.bool_(True),
        "10",
        1 + 2j,
        np.array(10.0),
        np.array([10.0]),
    ],
)
def test_adjust_brightness_rejects_invalid_offset_types(
    invalid_offset: object,
) -> None:
    """Brightness rejects values that are not supported real scalars."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(TypeError):
        adjust_brightness(frame, offset=invalid_offset)


@pytest.mark.parametrize(
    "invalid_offset",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_adjust_brightness_rejects_non_finite_offsets(
    invalid_offset: float,
) -> None:
    """Brightness offsets must be finite."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(ValueError):
        adjust_brightness(frame, offset=invalid_offset)


# ---------------------------------------------------------------------------
# Contrast adjustment
# ---------------------------------------------------------------------------


def test_adjust_contrast_factor_zero_maps_to_declared_midpoint() -> None:
    """A zero contrast factor maps color values to the declared midpoint."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 50, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_contrast(frame, factor=0)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[128, 128, 128]], dtype=np.uint8),
    )


def test_adjust_contrast_factor_one_preserves_exact_pixels() -> None:
    """A contrast factor of one is an exact identity transformation."""

    frame = _make_frame(PixelFormat.RGB, np.float32)
    original_pixels = frame.pixels.copy()

    result = adjust_contrast(frame, factor=1)

    np.testing.assert_array_equal(result.pixels, original_pixels)

    _assert_output_contract(frame, result, original_pixels)


def test_adjust_contrast_compresses_contrast() -> None:
    """A factor between zero and one moves values toward the midpoint."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 64, 128, 192, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_contrast(frame, factor=0.5)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[64, 96, 128, 160, 191]], dtype=np.uint8),
    )


def test_adjust_contrast_expands_contrast() -> None:
    """A factor greater than one moves values away from the midpoint."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 64, 128, 192, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_contrast(frame, factor=2)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[0, 0, 128, 255, 255]], dtype=np.uint8),
    )


def test_adjust_contrast_uses_declared_range_not_image_extrema() -> None:
    """Contrast midpoint comes from PixelValueRange, not observed pixels."""

    frame = ImageFrame(
        pixels=np.array(
            [[100, 120, 140]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 200),
    )

    result = adjust_contrast(frame, factor=0.5)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[100, 110, 120]], dtype=np.uint8),
    )


def test_adjust_contrast_uses_nonzero_declared_range() -> None:
    """Contrast adjustment uses the midpoint of a nonzero declared range."""

    frame = ImageFrame(
        pixels=np.array(
            [[10, 60, 110, 160, 210]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10, 210),
    )

    result = adjust_contrast(frame, factor=0.5)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[60, 85, 110, 135, 160]], dtype=np.uint8),
    )


def test_adjust_contrast_saturates_expanded_values() -> None:
    """Contrast expansion clips values at the declared range endpoints."""

    frame = ImageFrame(
        pixels=np.array(
            [[10, 50, 110, 170, 210]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10, 210),
    )

    result = adjust_contrast(frame, factor=3)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[10, 10, 110, 210, 210]], dtype=np.uint8),
    )


def test_adjust_contrast_handles_fractional_midpoint_for_integer_output() -> None:
    """A fractional contrast midpoint uses ties-to-even integer rounding."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 64, 128, 192, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_contrast(frame, factor=0)

    # The midpoint is 127.5, which rounds to 128 using ties-to-even.
    np.testing.assert_array_equal(
        result.pixels,
        np.full((1, 5), 128, dtype=np.uint8),
    )


@pytest.mark.parametrize(
    "pixel_format",
    list(PixelFormat),
)
@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_adjust_contrast_supports_all_image_representations(
    pixel_format: PixelFormat,
    dtype: type,
) -> None:
    """Contrast preserves all supported image representations."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    factor = 1.5
    midpoint = (frame.value_range.minimum + frame.value_range.maximum) / 2.0

    expected = original_pixels.astype(np.float64)

    if pixel_format is PixelFormat.GRAYSCALE:
        expected = midpoint + factor * (expected - midpoint)
    else:
        expected[..., :3] = midpoint + factor * (expected[..., :3] - midpoint)

        if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
            expected[..., 3] = original_pixels[..., 3]

    expected = np.clip(
        expected,
        frame.value_range.minimum,
        frame.value_range.maximum,
    )

    if dtype in (np.uint8, np.uint16):
        expected = np.rint(expected).astype(dtype)
    else:
        expected = expected.astype(np.float32)

    result = adjust_contrast(frame, factor=factor)

    np.testing.assert_array_equal(result.pixels, expected)

    _assert_output_contract(frame, result, original_pixels)

    if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
        np.testing.assert_array_equal(
            result.pixels[..., 3],
            original_pixels[..., 3],
        )


@pytest.mark.parametrize(
    "invalid_factor",
    [
        -0.1,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_adjust_contrast_rejects_negative_or_non_finite_factors(
    invalid_factor: float,
) -> None:
    """Contrast factors must be finite and non-negative."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(ValueError):
        adjust_contrast(frame, factor=invalid_factor)


@pytest.mark.parametrize(
    "invalid_factor",
    [
        True,
        False,
        np.bool_(True),
        "1.5",
        1 + 2j,
        np.array(1.5),
        np.array([1.5]),
    ],
)
def test_adjust_contrast_rejects_invalid_factor_types(
    invalid_factor: object,
) -> None:
    """Contrast factors must be supported real numeric scalars."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(TypeError):
        adjust_contrast(frame, factor=invalid_factor)


# ---------------------------------------------------------------------------
# Gamma adjustment
# ---------------------------------------------------------------------------


def test_adjust_gamma_below_one_brightens_normalized_intensities() -> None:
    """Gamma below one increases intermediate normalized intensities."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 64, 128, 192, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_gamma(frame, gamma=0.5)

    expected = np.array(
        [[0, 128, 181, 221, 255]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(result.pixels, expected)


def test_adjust_gamma_above_one_darkens_normalized_intensities() -> None:
    """Gamma above one decreases intermediate normalized intensities."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 64, 128, 192, 255]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = adjust_gamma(frame, gamma=2)

    expected = np.array(
        [[0, 16, 64, 145, 255]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(result.pixels, expected)


def test_adjust_gamma_one_preserves_exact_pixels_and_ownership() -> None:
    """Gamma one returns an independent exact copy."""

    frame = _make_frame(PixelFormat.RGB, np.float32)
    original_pixels = frame.pixels.copy()

    result = adjust_gamma(frame, gamma=1)

    np.testing.assert_array_equal(result.pixels, original_pixels)

    _assert_output_contract(frame, result, original_pixels)


def test_adjust_gamma_uses_nonzero_declared_range_minimum() -> None:
    """Gamma normalization and restoration respect a nonzero minimum."""

    frame = ImageFrame(
        pixels=np.array(
            [[10, 60, 110, 160, 210]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10, 210),
    )

    result = adjust_gamma(frame, gamma=2)

    expected = np.array(
        [[10, 22, 60, 122, 210]],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(result.pixels, expected)


def test_adjust_gamma_uses_fractional_declared_range() -> None:
    """Gamma correction works with a fractional declared intensity range."""

    frame = ImageFrame(
        pixels=np.array(
            [[-0.5, 0.0, 0.5, 1.0, 1.5]],
            dtype=np.float32,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(-0.5, 1.5),
    )

    result = adjust_gamma(frame, gamma=2)

    expected = np.array(
        [[-0.5, -0.375, 0.0, 0.625, 1.5]],
        dtype=np.float32,
    )

    np.testing.assert_allclose(
        result.pixels,
        expected,
        rtol=1e-6,
        atol=1e-7,
    )


def test_adjust_gamma_uses_declared_range_not_dtype_limits() -> None:
    """Gamma normalization must not assume the full uint8 range."""

    frame = ImageFrame(
        pixels=np.array(
            [[20, 40, 60, 80, 100]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(20, 100),
    )

    result = adjust_gamma(frame, gamma=2)

    np.testing.assert_array_equal(
        result.pixels,
        np.array([[20, 25, 40, 65, 100]], dtype=np.uint8),
    )


@pytest.mark.parametrize(
    "pixel_format",
    list(PixelFormat),
)
@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_adjust_gamma_supports_all_image_representations(
    pixel_format: PixelFormat,
    dtype: type,
) -> None:
    """Gamma correction preserves every supported representation."""

    frame = _make_frame(pixel_format, dtype)
    original_pixels = frame.pixels.copy()

    gamma = 2.0
    minimum = float(frame.value_range.minimum)
    maximum = float(frame.value_range.maximum)
    span = maximum - minimum

    expected = original_pixels.astype(np.float64)

    if pixel_format is PixelFormat.GRAYSCALE:
        normalized = (expected - minimum) / span
        expected = minimum + np.power(normalized, gamma) * span
    else:
        normalized = (expected[..., :3] - minimum) / span

        expected[..., :3] = minimum + np.power(normalized, gamma) * span

        if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
            expected[..., 3] = original_pixels[..., 3]

    expected = np.clip(expected, minimum, maximum)

    if dtype in (np.uint8, np.uint16):
        expected = np.rint(expected).astype(dtype)
    else:
        expected = expected.astype(np.float32)

    result = adjust_gamma(frame, gamma=gamma)

    np.testing.assert_allclose(
        result.pixels,
        expected,
        rtol=1e-6,
        atol=1e-7,
    )

    _assert_output_contract(frame, result, original_pixels)

    if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
        np.testing.assert_array_equal(
            result.pixels[..., 3],
            original_pixels[..., 3],
        )


@pytest.mark.parametrize(
    "invalid_gamma",
    [
        0,
        -0.1,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_adjust_gamma_rejects_non_positive_or_non_finite_values(
    invalid_gamma: float,
) -> None:
    """Gamma must be finite and strictly positive."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(ValueError):
        adjust_gamma(frame, gamma=invalid_gamma)


@pytest.mark.parametrize(
    "invalid_gamma",
    [
        True,
        False,
        np.bool_(True),
        "2.0",
        1 + 2j,
        np.array(2.0),
        np.array([2.0]),
    ],
)
def test_adjust_gamma_rejects_invalid_parameter_types(
    invalid_gamma: object,
) -> None:
    """Gamma accepts only supported real numeric scalars."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(TypeError):
        adjust_gamma(frame, gamma=invalid_gamma)


@pytest.mark.parametrize(
    ("pixels", "value_range", "expected"),
    [
        (
            np.array([[0, 64, 128, 192, 255]], dtype=np.uint8),
            PixelValueRange(0, 255),
            np.array([[255, 191, 127, 63, 0]], dtype=np.uint8),
        ),
        (
            np.array([[10, 60, 110, 160, 210]], dtype=np.uint8),
            PixelValueRange(10, 210),
            np.array([[210, 160, 110, 60, 10]], dtype=np.uint8),
        ),
        (
            np.array([[0.1, 0.3, 0.6, 0.9]], dtype=np.float32),
            PixelValueRange(0.1, 0.9),
            np.array([[0.9, 0.7, 0.4, 0.1]], dtype=np.float32),
        ),
    ],
)
def test_invert_intensity_uses_declared_range(
    pixels: np.ndarray,
    value_range: PixelValueRange,
    expected: np.ndarray,
) -> None:
    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=value_range,
    )

    result = invert_intensity(frame)

    np.testing.assert_allclose(result.pixels, expected, rtol=1e-6, atol=1e-6)
    assert result.pixels.dtype == frame.pixels.dtype
    assert result.pixel_format is frame.pixel_format
    assert result.value_range == frame.value_range
    assert not np.shares_memory(result.pixels, frame.pixels)


def test_invert_intensity_preserves_alpha_exactly() -> None:
    pixels = np.array(
        [[[10, 60, 110, 10], [160, 210, 10, 128], [60, 110, 160, 210]]],
        dtype=np.uint8,
    )
    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.RGBA,
        value_range=PixelValueRange(10, 210),
    )

    result = invert_intensity(frame)

    np.testing.assert_array_equal(
        result.pixels[..., 3],
        frame.pixels[..., 3],
    )
    np.testing.assert_array_equal(
        result.pixels[..., :3],
        np.array([[[210, 160, 110], [60, 10, 210], [160, 110, 60]]]),
    )


def test_invert_intensity_returns_independent_copy_for_symmetric_input() -> None:
    pixels = np.array([[0, 127.5, 255]], dtype=np.float32)
    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    result = invert_intensity(frame)

    np.testing.assert_array_equal(
        result.pixels, np.array([[255.0, 127.5, 0.0]], dtype=np.float32)
    )
    assert not np.shares_memory(result.pixels, frame.pixels)


@pytest.mark.parametrize(
    ("pixels", "value_range", "input_range", "expected"),
    [
        (
            np.array([[0, 25, 50, 75, 100]], dtype=np.uint8),
            PixelValueRange(0, 255),
            PixelValueRange(0, 100),
            np.array([[0, 64, 128, 191, 255]], dtype=np.uint8),
        ),
        (
            np.array([[10, 50, 100, 150, 210]], dtype=np.uint8),
            PixelValueRange(10, 210),
            PixelValueRange(50, 150),
            np.array([[10, 10, 110, 210, 210]], dtype=np.uint8),
        ),
        (
            np.array([[10.0, 35.0, 50.0, 65.0, 90.0]], dtype=np.float32),
            PixelValueRange(10.0, 110.0),
            PixelValueRange(20.0, 80.0),
            np.array([[10.0, 35.0, 60.0, 85.0, 110.0]], dtype=np.float32),
        ),
    ],
)
def test_rescale_intensity_maps_input_interval_to_declared_range(
    pixels: np.ndarray,
    value_range: PixelValueRange,
    input_range: PixelValueRange,
    expected: np.ndarray,
) -> None:
    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=value_range,
    )

    result = rescale_intensity(frame, input_range=input_range)

    np.testing.assert_allclose(result.pixels, expected, rtol=1e-6, atol=1e-6)
    assert result.pixels.dtype == frame.pixels.dtype
    assert result.pixel_format is frame.pixel_format
    assert result.value_range == frame.value_range
    assert not np.shares_memory(result.pixels, frame.pixels)


def test_rescale_intensity_uses_ties_to_even_rounding() -> None:
    frame = ImageFrame(
        pixels=np.array([[0, 1, 2, 3, 4]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 4),
    )

    result = rescale_intensity(
        frame,
        input_range=PixelValueRange(0, 8),
    )

    # Mapping to [0, 4] produces [0, 0.5, 1, 1.5, 2].
    # NumPy ties-to-even rounding gives [0, 0, 1, 2, 2].
    np.testing.assert_array_equal(
        result.pixels,
        np.array([[0, 0, 1, 2, 2]], dtype=np.uint8),
    )


def test_rescale_intensity_preserves_alpha_exactly() -> None:
    pixels = np.array(
        [[[0, 50, 100, 0], [150, 200, 25, 128], [75, 125, 175, 200]]],
        dtype=np.uint8,
    )
    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.RGBA,
        value_range=PixelValueRange(0, 200),
    )

    result = rescale_intensity(
        frame,
        input_range=PixelValueRange(0, 100),
    )

    np.testing.assert_array_equal(result.pixels[..., 3], frame.pixels[..., 3])


def test_rescale_intensity_identity_returns_independent_copy() -> None:
    pixels = np.array([[0.0, 0.25, 0.5, 0.75, 1.0]], dtype=np.float32)
    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.0, 1.0),
    )

    result = rescale_intensity(
        frame,
        input_range=PixelValueRange(0.0, 1.0),
    )

    np.testing.assert_array_equal(result.pixels, frame.pixels)
    assert not np.shares_memory(result.pixels, frame.pixels)


def test_rescale_intensity_rejects_input_range_with_zero_float64_span() -> None:
    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    input_range = PixelValueRange(2**60, 2**60 + 1)

    with pytest.raises(ValueError):
        rescale_intensity(frame, input_range=input_range)


def test_threshold_image_uses_inclusive_threshold() -> None:
    """Pixels equal to the threshold receive the maximum output value."""

    frame = ImageFrame(
        pixels=np.array([[0, 49, 50, 51, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    original_pixels = frame.pixels.copy()
    result = threshold_image(frame, threshold=50)

    expected = np.array([[0, 0, 100, 100, 100]], dtype=np.uint8)

    np.testing.assert_array_equal(result.pixels, expected)
    np.testing.assert_array_equal(frame.pixels, original_pixels)

    assert result is not frame
    assert result.pixel_format is frame.pixel_format
    assert result.value_range == frame.value_range
    assert not np.shares_memory(result.pixels, frame.pixels)
    assert not result.pixels.flags.writeable


def test_threshold_image_uses_representable_integer_endpoints() -> None:
    """Binary output uses integer endpoints contained in the declared range."""

    frame = ImageFrame(
        pixels=np.array([[11, 100, 210]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10.5, 210.5),
    )

    result = threshold_image(frame, threshold=100)

    np.testing.assert_array_equal(
        result.pixels, np.array([[11, 210, 210]], dtype=np.uint8)
    )


def test_threshold_image_uses_representable_float32_endpoints() -> None:
    """Binary output respects float32 values contained in the declared range."""

    frame = ImageFrame(
        pixels=np.array([[0.0, 0.05, 0.09]], dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.0, 0.1),
    )

    result = threshold_image(frame, threshold=0.05)

    maximum = np.nextafter(
        np.float32(0.1),
        np.float32(-np.inf),
    )

    expected = np.array([[0.0, maximum, maximum]], dtype=np.float32)

    np.testing.assert_array_equal(result.pixels, expected)
    assert result.pixels.dtype == np.dtype(np.float32)


def test_threshold_image_rejects_color_images() -> None:
    """Thresholding is restricted to grayscale images."""

    frame = ImageFrame(
        pixels=np.array([[[10, 20, 30]]], dtype=np.uint8),
        pixel_format=PixelFormat.RGB,
        value_range=PixelValueRange(0, 255),
    )

    with pytest.raises(ValueError, match="grayscale"):
        threshold_image(frame, threshold=20)


@pytest.mark.parametrize(
    "threshold",
    [-1.0, 101.0, np.nan, np.inf, -np.inf],
)
def test_threshold_image_rejects_invalid_threshold_values(
    threshold: float,
) -> None:
    """Thresholds must be finite and inside the declared value range."""

    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    with pytest.raises(ValueError):
        threshold_image(frame, threshold=threshold)


@pytest.mark.parametrize(
    "threshold",
    [True, "50", np.array(50)],
)
def test_threshold_image_rejects_unsupported_threshold_types(
    threshold: object,
) -> None:
    """Threshold parameters must be real numeric scalars."""

    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    with pytest.raises(TypeError):
        threshold_image(frame, threshold=threshold)


def test_threshold_image_supports_uint16() -> None:
    """Thresholding preserves uint16 representation."""

    frame = ImageFrame(
        pixels=np.array([[100, 500, 1000]], dtype=np.uint16),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(100, 1000),
    )

    result = threshold_image(frame, threshold=500)

    expected = np.array([[100, 1000, 1000]], dtype=np.uint16)
    np.testing.assert_array_equal(result.pixels, expected)
    assert result.pixels.dtype == np.dtype(np.uint16)


def test_threshold_image_rejects_integer_range_with_one_output_value() -> None:
    """Thresholding requires two distinct representable integer levels."""

    frame = ImageFrame(
        pixels=np.array([[1]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(1.0, 1.5),
    )

    with pytest.raises(ValueError, match="two distinct"):
        threshold_image(frame, threshold=1.0)


def test_threshold_image_rejects_float32_range_with_one_output_value() -> None:
    """Thresholding requires two distinct representable float32 levels."""

    frame = ImageFrame(
        pixels=np.array([[0.1]], dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.1, 0.100000005),
    )

    with pytest.raises(ValueError, match="two distinct"):
        threshold_image(frame, threshold=0.1)


class _UnconvertibleReal:
    """A Real scalar whose float conversion raises TypeError."""

    def __float__(self) -> float:
        raise TypeError("float conversion is unavailable")


Real.register(_UnconvertibleReal)


def test_adjust_brightness_rejects_real_scalar_with_failed_float_conversion() -> None:
    """Float conversion errors are normalized to ValueError."""

    frame = _make_frame(PixelFormat.GRAYSCALE, np.uint8)

    with pytest.raises(ValueError, match="offset must be finite"):
        adjust_brightness(frame, offset=_UnconvertibleReal())


@pytest.mark.parametrize(
    ("operation", "kwargs"),
    [
        (adjust_brightness, {"offset": 1.0}),
        (adjust_contrast, {"factor": 1.5}),
        (adjust_gamma, {"gamma": 2.0}),
        (invert_intensity, {}),
        (
            rescale_intensity,
            {"input_range": PixelValueRange(0, 100)},
        ),
        (threshold_image, {"threshold": 50}),
    ],
    ids=[
        "brightness",
        "contrast",
        "gamma",
        "inversion",
        "rescaling",
        "thresholding",
    ],
)
def test_photometric_operations_reject_invalid_frame_types(
    operation: Callable[..., object],
    kwargs: dict[str, object],
) -> None:
    """Every public operation requires an ImageFrame."""

    with pytest.raises(TypeError, match="frame must be an ImageFrame"):
        operation(None, **kwargs)


def test_rescale_intensity_rejects_invalid_input_range_type() -> None:
    """Rescaling requires a PixelValueRange input interval."""

    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    with pytest.raises(TypeError, match="PixelValueRange"):
        rescale_intensity(frame, input_range=None)  # type: ignore[arg-type]


def test_rescale_intensity_rejects_overflowing_float64_span() -> None:
    """A finite input interval must also have a finite float64 span."""

    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    input_range = PixelValueRange(-1e308, 1e308)

    with pytest.raises(ValueError, match="finite positive float64 span"):
        rescale_intensity(frame, input_range=input_range)


def test_rescale_intensity_rejects_input_endpoints_overflowing_float64() -> None:
    """Input endpoints must be representable as finite float64 values."""

    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    input_range = PixelValueRange(10**400, 10**400 + 1)

    with pytest.raises(ValueError, match="represented as float64"):
        rescale_intensity(frame, input_range=input_range)


def test_threshold_image_uses_inward_float32_lower_boundary() -> None:
    """The minimum binary output must not fall below the declared minimum."""

    minimum = np.nextafter(
        np.float32(0.9),
        np.float32(np.inf),
    )

    frame = ImageFrame(
        pixels=np.array([[minimum, 0.95, 1.0]], dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.9, 1.0),
    )

    result = threshold_image(frame, threshold=0.95)

    expected = np.array([[minimum, 1.0, 1.0]], dtype=np.float32)

    np.testing.assert_array_equal(result.pixels, expected)
    assert np.all(result.pixels >= 0.9)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0, [[100, 100, 100]]),
        (100, [[0, 0, 100]]),
    ],
    ids=["declared-minimum", "declared-maximum"],
)
def test_threshold_image_accepts_declared_range_threshold(
    threshold: int,
    expected: list[list[int]],
) -> None:
    """Threshold values at either declared endpoint are valid."""

    frame = ImageFrame(
        pixels=np.array([[0, 50, 100]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 100),
    )

    result = threshold_image(frame, threshold=threshold)

    np.testing.assert_array_equal(result.pixels, np.array(expected, dtype=np.uint8))
