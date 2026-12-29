"""Intensity and photometric transformations for ImageFrame objects."""

from __future__ import annotations

from math import ceil, floor, isfinite
from numbers import Real

import numpy as np
from numpy.typing import NDArray

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange

FloatArray = NDArray[np.float64]


def _validate_real_parameter(value: object, *, name: str) -> float:
    """Validate and convert a supported real-valued parameter."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real numeric scalar.")

    try:
        result = float(value)
    except Exception as exc:
        raise ValueError(f"{name} must be finite.") from exc

    if not isfinite(result):
        raise ValueError(f"{name} must be finite.")

    return result


def _validate_frame(frame: object) -> ImageFrame:
    """Validate the input image representation."""

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame")

    return frame


def _validate_pixel_value_range(value: object) -> PixelValueRange:
    """Validate a declared pixel value range."""

    if not isinstance(value, PixelValueRange):
        raise TypeError("input_range must be a PixelValueRange.")

    return value


def _float64_range(value_range: PixelValueRange) -> tuple[float, float]:
    """Return range endpoints represented as float64 values."""

    try:
        minimum = float(value_range.minimum)
        maximum = float(value_range.maximum)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Value range cannot be represented as float64.") from exc

    if not isfinite(minimum) or not isfinite(maximum):
        raise ValueError("Value range endpoints must be finite in float64.")

    if maximum <= minimum:
        raise ValueError("Value range must have a positive float64 span.")

    return minimum, maximum


def _float32_bounds(value_range: PixelValueRange) -> tuple[np.float32, np.float32]:
    """Find the float32 values contained within the declared range."""

    minimum, maximum = _float64_range(value_range)

    with np.errstate(over="ignore", invalid="ignore"):
        lower = np.float32(minimum)
        upper = np.float32(maximum)

    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("Value range cannot be represented as float32.")

    if float(lower) < minimum:
        lower = np.nextafter(lower, np.float32(np.inf))

    if float(upper) > maximum:
        upper = np.nextafter(upper, np.float32(-np.inf))

    if lower > upper:
        raise ValueError("Value range contains no representable float32 value.")

    return lower, upper


def _output_limits(
    frame: ImageFrame,
) -> tuple[int | np.float32, int | np.float32]:
    """Return representable output limits within the frame's declared range."""

    if frame.pixels.dtype == np.dtype(np.float32):
        return _float32_bounds(frame.value_range)

    dtype_limits = np.iinfo(frame.pixels.dtype)
    minimum = max(dtype_limits.min, ceil(frame.value_range.minimum))
    maximum = min(dtype_limits.max, floor(frame.value_range.maximum))

    if minimum > maximum:
        raise ValueError("Declared range contains no representable integer value.")

    return minimum, maximum


def _identity_result(frame: ImageFrame) -> ImageFrame:
    """Return an independent copy without changing pixel values."""

    return ImageFrame(
        pixels=frame.pixels,
        pixel_format=frame.pixel_format,
        value_range=frame.value_range,
    )


def _build_result(frame: ImageFrame, values: FloatArray) -> ImageFrame:
    """Quantize, clip, preserve alpha, and construct a new ImageFrame."""

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.array(values, dtype=np.float64, copy=True)

    if not np.all(np.isfinite(result)):
        raise ValueError("Transformation produced nonfinite pixel values.")

    if frame.pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
        complete_result = np.empty(frame.pixels.shape, dtype=np.float64)
        complete_result[..., :3] = result
        complete_result[..., 3] = frame.pixels[..., 3]
        result = complete_result

    minimum, maximum = _output_limits(frame)

    if frame.pixels.dtype == np.dtype(np.float32):
        result = np.clip(result, minimum, maximum).astype(np.float32)
    else:
        result = np.rint(result)
        result = np.clip(result, minimum, maximum)
        result = result.astype(frame.pixels.dtype)

    return ImageFrame(
        pixels=result, pixel_format=frame.pixel_format, value_range=frame.value_range
    )


def _source_values(frame: ImageFrame) -> FloatArray:
    """Convert color components to float64 for numerical processing."""

    pixels = frame.pixels

    if frame.pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
        pixels = pixels[..., :3]

    return np.asarray(pixels, dtype=np.float64)


def adjust_brightness(frame: ImageFrame, *, offset: Real) -> ImageFrame:
    """Add an offset to every intensity value."""

    frame = _validate_frame(frame)

    offset_value = _validate_real_parameter(offset, name="offset")

    if offset_value == 0.0:
        return _identity_result(frame)

    with np.errstate(over="ignore", invalid="ignore"):
        values = _source_values(frame) + offset_value

    return _build_result(frame, values)


def adjust_contrast(frame: ImageFrame, *, factor: Real) -> ImageFrame:
    """Adjust contrast around the midpoint of the declared value range."""

    frame = _validate_frame(frame)

    factor_value = _validate_real_parameter(factor, name="factor")

    if factor_value < 0.0:
        raise ValueError("factor must be nonnegative.")

    if factor_value == 1.0:
        return _identity_result(frame)

    minimum, maximum = _float64_range(frame.value_range)
    midpoint = minimum + (maximum - minimum) / 2.0

    with np.errstate(over="ignore", invalid="ignore"):
        values = midpoint + factor_value * (_source_values(frame) - midpoint)

    return _build_result(frame, values)


def adjust_gamma(frame: ImageFrame, *, gamma: Real) -> ImageFrame:
    """Apply gamma correction relative to the declared value range."""

    frame = _validate_frame(frame)

    gamma_value = _validate_real_parameter(gamma, name="gamma")

    if gamma_value <= 0.0:
        raise ValueError("gamma must be greater than zero.")

    if gamma_value == 1.0:
        return _identity_result(frame)

    minimum, maximum = _float64_range(frame.value_range)
    span = maximum - minimum

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        normalized = (_source_values(frame) - minimum) / span
        normalized = np.clip(normalized, 0.0, 1.0)
        corrected = np.power(normalized, gamma_value)
        values = minimum + corrected * span

    return _build_result(frame, values)


def invert_intensity(frame: ImageFrame) -> ImageFrame:
    """Invert intensity values within the declared value range."""

    frame = _validate_frame(frame)

    minimum, maximum = _float64_range(frame.value_range)

    with np.errstate(over="ignore", invalid="ignore"):
        values = minimum + (maximum - _source_values(frame))

    return _build_result(frame, values)


def rescale_intensity(
    frame: ImageFrame,
    *,
    input_range: PixelValueRange,
) -> ImageFrame:
    """Map an explicit input interval into the frame's declared value range."""

    frame = _validate_frame(frame)

    input_range = _validate_pixel_value_range(input_range)

    input_minimum, input_maximum = _float64_range(input_range)
    output_minimum, output_maximum = _float64_range(frame.value_range)

    if input_range == frame.value_range:
        return _identity_result(frame)

    input_span = input_maximum - input_minimum
    output_span = output_maximum - output_minimum

    if not isfinite(input_span) or input_span <= 0.0:
        raise ValueError("Input range must have a finite positive float64 span.")

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        clipped = np.clip(
            _source_values(frame),
            input_minimum,
            input_maximum,
        )

        normalized = (clipped - input_minimum) / input_span
        values = output_minimum + normalized * output_span

    return _build_result(frame, values)


def threshold_image(frame: ImageFrame, *, threshold: Real) -> ImageFrame:
    """Apply an inclusive binary threshold to a grayscale image."""

    frame = _validate_frame(frame)

    if frame.pixel_format is not PixelFormat.GRAYSCALE:
        raise ValueError("threshold_image supports grayscale images only.")

    threshold_value = _validate_real_parameter(threshold, name="threshold")
    minimum, maximum = _float64_range(frame.value_range)

    if not minimum <= threshold_value <= maximum:
        raise ValueError("threshold must be within the declared value range.")

    output_minimum, output_maximum = _output_limits(frame)

    if output_minimum == output_maximum:
        raise ValueError(
            "Thresholding requires at least two distinct representable output values."
        )

    values = np.where(
        frame.pixels >= threshold_value,
        output_maximum,
        output_minimum,
    )

    return _build_result(frame, values)
