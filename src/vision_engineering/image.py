"""Validated image representations for computer vision applications."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np


class PixelFormat(StrEnum):
    """Supported pixel component organizations and channel orderings."""

    GRAYSCALE = "grayscale"
    RGB = "rgb"
    BGR = "bgr"
    RGBA = "rgba"
    BGRA = "bgra"


@dataclass(frozen=True, slots=True)
class PixelValueRange:
    """Defines the permitted numerical range of image pixel values."""

    minimum: int | float
    maximum: int | float

    def __post_init__(self) -> None:
        """Validate the numerical boundaries of the range."""

        for name, value in (
            ("minimum", self.minimum),
            ("maximum", self.maximum),
        ):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):
                raise TypeError(f"{name} must be a real numeric value.")

            if isinstance(value, (float, np.floating)) and not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")

        if self.minimum >= self.maximum:
            raise ValueError("minimum must be smaller than maximum.")


class ImageFrame:
    """An image with validated layout, dtype, and pixel value range.

    ImageFrame takes ownership of an independent copy of its input pixels.
    Its public pixels property exposes a read-only view.
    """

    __slots__ = ("_pixels", "_pixel_format", "_value_range")

    _SUPPORTED_DTYPES: Final = (
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.float32),
    )

    def __init__(
        self,
        pixels: object,
        pixel_format: object,
        value_range: object,
    ) -> None:
        """Construct an image frame after validating its representation."""

        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy ndarray.")

        if not isinstance(pixel_format, PixelFormat):
            raise TypeError("pixel_format must be a PixelFormat value.")

        if not isinstance(value_range, PixelValueRange):
            raise TypeError("value_range must be a PixelValueRange instance.")

        self._validate_dtype(pixels)
        self._validate_layout(pixels, pixel_format)

        pixel_storage = pixels.tobytes(order="C")
        owned_pixels = np.frombuffer(
            pixel_storage,
            dtype=pixels.dtype,
        ).reshape(pixels.shape)

        self._validate_value_range(owned_pixels, value_range)

        self._pixels = owned_pixels
        self._pixel_format = pixel_format
        self._value_range = value_range

    @property
    def pixels(self) -> np.ndarray:
        """Return a read-only view of the image pixels."""

        pixels_view = self._pixels.view()
        pixels_view.setflags(write=False)
        return pixels_view

    @property
    def pixel_format(self) -> PixelFormat:
        """Return the image color representation."""

        return self._pixel_format

    @property
    def value_range(self) -> PixelValueRange:
        """Return the declared numerical pixel value range."""

        return self._value_range

    @property
    def height(self) -> int:
        """Return the image height in pixels."""

        return self._pixels.shape[0]

    @property
    def width(self) -> int:
        """Return the image width in pixels."""

        return self._pixels.shape[1]

    def reorder_channels(self, target_format: object) -> ImageFrame:
        """Return a new image with an explicitly reordered pixel format."""

        if not isinstance(target_format, PixelFormat):
            raise TypeError("target_format must be a PixelFormat value.")

        channel_indices_by_format = {
            (PixelFormat.RGB, PixelFormat.BGR): (2, 1, 0),
            (PixelFormat.BGR, PixelFormat.RGB): (2, 1, 0),
            (PixelFormat.RGBA, PixelFormat.BGRA): (2, 1, 0, 3),
            (PixelFormat.BGRA, PixelFormat.RGBA): (2, 1, 0, 3),
        }

        channel_indices = channel_indices_by_format.get(
            (self._pixel_format, target_format)
        )

        if channel_indices is None:
            raise ValueError(
                "Unsupported pixel format reordering: "
                f"{self._pixel_format.value} to {target_format.value}"
            )

        reordered_pixels = self._pixels[..., list(channel_indices)]

        return ImageFrame(
            pixels=reordered_pixels,
            pixel_format=target_format,
            value_range=self._value_range,
        )

    @classmethod
    def _validate_dtype(cls, pixels: np.ndarray) -> None:
        """Ensure the image uses a supported pixel data type."""

        if pixels.dtype not in cls._SUPPORTED_DTYPES:
            raise TypeError(f"Unsupported image dtype: {pixels.dtype}.")

    @staticmethod
    def _validate_layout(
        pixels: np.ndarray,
        pixel_format: PixelFormat,
    ) -> None:
        """Validate image dimensions and channel count."""

        if any(dimension <= 0 for dimension in pixels.shape[:2]):
            raise ValueError("Image height and width must be positive.")

        if pixel_format is PixelFormat.GRAYSCALE:
            if pixels.ndim != 2:
                raise ValueError(
                    "Grayscale images must use a two-dimensional HW layout."
                )

            return

        if pixels.ndim != 3:
            raise ValueError(
                f"{pixel_format.value.upper()} images must use a three-dimensional "
                "HWC layout."
            )

        expected_channels = {
            PixelFormat.RGB: 3,
            PixelFormat.BGR: 3,
            PixelFormat.RGBA: 4,
            PixelFormat.BGRA: 4,
        }[pixel_format]

        if pixels.shape[2] != expected_channels:
            raise ValueError(
                f"{pixel_format.value.upper()} images must have exactly "
                f"{expected_channels} channels."
            )

    @staticmethod
    def _validate_value_range(
        pixels: np.ndarray,
        value_range: PixelValueRange,
    ) -> None:
        """Validate declared bounds and actual pixel values."""

        if pixels.dtype.kind == "u":
            dtype_limits = np.iinfo(pixels.dtype)
            dtype_minimum = int(dtype_limits.min)
            dtype_maximum = int(dtype_limits.max)
        else:
            dtype_limits = np.finfo(pixels.dtype)
            dtype_minimum = float(dtype_limits.min)
            dtype_maximum = float(dtype_limits.max)

        if value_range.minimum < dtype_minimum or value_range.maximum > dtype_maximum:
            raise ValueError(
                f"Declared value range exceeds dtype limits for {pixels.dtype}."
            )

        if pixels.dtype.kind == "f" and not np.isfinite(pixels).all():
            raise ValueError("Floating-point pixels must contain only finite values.")

        pixel_minimum = pixels.min()
        pixel_maximum = pixels.max()

        if pixel_minimum < value_range.minimum or pixel_maximum > value_range.maximum:
            raise ValueError("Pixel values fall outside the declared value range.")
