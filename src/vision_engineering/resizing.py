"""Deterministic image resizing and resampling."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import overload

import numpy as np
from PIL import Image

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange


class ResamplingMethod(StrEnum):
    """Supported image resampling algorithms."""

    NEAREST = "nearest"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"
    LANCZOS = "lanczos"


_RESAMPLING_FILTERS = {
    ResamplingMethod.NEAREST: Image.Resampling.NEAREST,
    ResamplingMethod.BILINEAR: Image.Resampling.BILINEAR,
    ResamplingMethod.BICUBIC: Image.Resampling.BICUBIC,
    ResamplingMethod.LANCZOS: Image.Resampling.LANCZOS,
}


def _validate_dimension(name: str, value: object) -> int:
    """Validate and normalize an output dimension."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")

    dimension = int(value)

    if dimension <= 0:
        raise ValueError(f"{name} must be positive.")

    return dimension


def _resize_plane(
    pixels: np.ndarray,
    *,
    width: int,
    height: int,
    resampling: Image.Resampling,
) -> np.ndarray:
    """Resize one two-dimensional float32 plane using Pillow mode F."""

    source_plane = np.ascontiguousarray(pixels, dtype=np.float32)

    with Image.fromarray(source_plane) as source_image:
        with source_image.resize(
            (width, height),
            resample=resampling,
            reducing_gap=None,
        ) as resized_image:
            return np.array(
                resized_image,
                dtype=np.float32,
                copy=True,
            )


def _convert_output_values(
    pixels: np.ndarray,
    *,
    dtype: np.dtype,
    value_range: PixelValueRange,
) -> np.ndarray:
    """Apply finite-value checks, clipping, and dtype conversion."""

    if not np.isfinite(pixels).all():
        raise ValueError("Resampling produced non-finite pixel values.")

    if dtype in (np.dtype(np.uint8), np.dtype(np.uint16)):
        dtype_limits = np.iinfo(dtype)

        minimum = max(
            dtype_limits.min,
            math.ceil(float(value_range.minimum)),
        )
        maximum = min(
            dtype_limits.max,
            math.floor(float(value_range.maximum)),
        )

        if minimum > maximum:
            raise ValueError(
                "PixelValueRange contains no representable integer values."
            )

        rounded = np.rint(pixels)
        clipped = np.clip(rounded, minimum, maximum)

        return clipped.astype(dtype)

    if dtype == np.dtype(np.float32):
        clipped = np.clip(
            pixels,
            value_range.minimum,
            value_range.maximum,
        )

        return np.asarray(clipped, dtype=np.float32)

    raise TypeError(f"Unsupported image dtype: {dtype}.")


def _resize_independent_channels(
    pixels: np.ndarray,
    *,
    width: int,
    height: int,
    resampling: Image.Resampling,
) -> np.ndarray:
    """Resize grayscale or independently processed color channels."""

    if pixels.ndim == 2:
        return _resize_plane(
            pixels,
            width=width,
            height=height,
            resampling=resampling,
        )

    resized_channels = [
        _resize_plane(
            pixels[..., channel_index],
            width=width,
            height=height,
            resampling=resampling,
        )
        for channel_index in range(pixels.shape[2])
    ]

    return np.stack(resized_channels, axis=-1)


def _resize_with_premultiplied_alpha(
    frame: ImageFrame,
    *,
    width: int,
    height: int,
    resampling: Image.Resampling,
) -> np.ndarray:
    """Resize RGBA or BGRA data using premultiplied-alpha interpolation."""

    pixels = frame.pixels

    minimum = float(frame.value_range.minimum)
    maximum = float(frame.value_range.maximum)
    value_span = maximum - minimum

    source_alpha = (pixels[..., 3].astype(np.float64) - minimum) / value_span

    normalized_alpha = np.asarray(
        np.clip(source_alpha, 0.0, 1.0),
        dtype=np.float32,
    )

    resized_alpha = _resize_plane(
        normalized_alpha,
        width=width,
        height=height,
        resampling=resampling,
    )

    if not np.isfinite(resized_alpha).all():
        raise ValueError("Alpha resampling produced non-finite values.")

    resized_alpha = np.clip(resized_alpha, 0.0, 1.0)

    resized_colors = []

    for channel_index in range(3):
        source_color = pixels[..., channel_index].astype(np.float32)

        premultiplied_color = source_color * normalized_alpha

        resized_premultiplied_color = _resize_plane(
            premultiplied_color,
            width=width,
            height=height,
            resampling=resampling,
        )

        resized_color = np.full(
            (height, width),
            minimum,
            dtype=np.float32,
        )

        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            np.divide(
                resized_premultiplied_color,
                resized_alpha,
                out=resized_color,
                where=resized_alpha > 0.0,
            )

        resized_colors.append(resized_color)

    restored_alpha = minimum + (resized_alpha.astype(np.float64) * value_span)

    resized_colors.append(np.asarray(restored_alpha, dtype=np.float32))

    return np.stack(resized_colors, axis=-1)


@overload
def resize_image(
    frame: ImageFrame,
    *,
    width: int | np.integer,
    height: int | np.integer,
    resampling: ResamplingMethod,
) -> ImageFrame: ...


def resize_image(
    frame: object,
    *,
    width: object,
    height: object,
    resampling: object,
) -> ImageFrame:
    """Resize an image to exact dimensions using the selected resampling method.

    The complete source image is resized to the requested dimensions.
    Aspect-ratio preservation, cropping, and padding are not performed.

    The output preserves the source pixel format, dtype, and declared
    PixelValueRange. The returned ImageFrame owns independent immutable
    pixel storage.

    Args:
        frame: Validated source image.
        width: Requested output width in pixels.
        height: Requested output height in pixels.
        resampling: Explicit interpolation algorithm.

    Returns:
        A new independently owned ImageFrame.

    Raises:
        TypeError: If the frame, dimensions, or resampling method have
            invalid types.
        ValueError: If dimensions are non-positive or interpolation produces
            non-finite values or cannot satisfy the declared integer range.
    """

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame instance.")

    output_width = _validate_dimension("width", width)
    output_height = _validate_dimension("height", height)

    if not isinstance(resampling, ResamplingMethod):
        raise TypeError("resampling must be a ResamplingMethod instance.")

    pillow_resampling = _RESAMPLING_FILTERS[resampling]

    # Identity resizing preserves every original pixel value exactly.
    # ImageFrame establishes independent, immutable output ownership.
    if output_width == frame.width and output_height == frame.height:
        return ImageFrame(
            pixels=frame.pixels,
            pixel_format=frame.pixel_format,
            value_range=frame.value_range,
        )

    is_alpha_format = frame.pixel_format in (
        PixelFormat.RGBA,
        PixelFormat.BGRA,
    )

    if is_alpha_format and resampling is not ResamplingMethod.NEAREST:
        interpolated_pixels = _resize_with_premultiplied_alpha(
            frame,
            width=output_width,
            height=output_height,
            resampling=pillow_resampling,
        )
    else:
        interpolated_pixels = _resize_independent_channels(
            frame.pixels,
            width=output_width,
            height=output_height,
            resampling=pillow_resampling,
        )

    output_pixels = _convert_output_values(
        interpolated_pixels,
        dtype=frame.pixels.dtype,
        value_range=frame.value_range,
    )

    return ImageFrame(
        pixels=output_pixels,
        pixel_format=frame.pixel_format,
        value_range=frame.value_range,
    )
