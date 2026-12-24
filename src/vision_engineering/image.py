"""Validated image representations for computer vision applications."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np


class ColorSpace(StrEnum):
    """Supported image color representations."""

    GRAYSCALE = "grayscale"
    RGB = "rgb"
    RGBA = "rgba"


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

    __slots__ = ("_pixels", "_color_space", "_value_range")

    _SUPPORTED_DTYPES: Final = (
        np.dtype(np.uint8),
        np.dtype(np.uint16),
        np.dtype(np.float32),
    )

    def __init__(
        self,
        pixels: object,
        color_space: object,
        value_range: object,
    ) -> None:
        """Construct an image frame after validating its representation."""

        if not isinstance(pixels, np.ndarray):
            raise TypeError("pixels must be a NumPy ndarray.")

        if not isinstance(color_space, ColorSpace):
            raise TypeError("color_space must be a ColorSpace value.")

        if not isinstance(value_range, PixelValueRange):
            raise TypeError("value_range must be a PixelValueRange instance.")

        self._validate_dtype(pixels)
        self._validate_layout(pixels, color_space)

        pixel_storage = pixels.tobytes(order="C")
        owned_pixels = np.frombuffer(
            pixel_storage,
            dtype=pixels.dtype,
        ).reshape(pixels.shape)

        self._validate_value_range(owned_pixels, value_range)

        self._pixels = owned_pixels
        self._color_space = color_space
        self._value_range = value_range

    @property
    def pixels(self) -> np.ndarray:
        """Return a read-only view of the image pixels."""

        pixels_view = self._pixels.view()
        pixels_view.setflags(write=False)
        return pixels_view

    @property
    def color_space(self) -> ColorSpace:
        """Return the image color representation."""

        return self._color_space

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

    @classmethod
    def _validate_dtype(cls, pixels: np.ndarray) -> None:
        """Ensure the image uses a supported pixel data type."""

        if pixels.dtype not in cls._SUPPORTED_DTYPES:
            raise TypeError(f"Unsupported image dtype: {pixels.dtype}.")

    @staticmethod
    def _validate_layout(
        pixels: np.ndarray,
        color_space: ColorSpace,
    ) -> None:
        """Validate image dimensions and channel count."""

        if any(dimension <= 0 for dimension in pixels.shape[:2]):
            raise ValueError("Image height and width must be positive.")

        if color_space is ColorSpace.GRAYSCALE:
            if pixels.ndim != 2:
                raise ValueError(
                    "Grayscale images must use a two-dimensional HW layout."
                )

            return

        if pixels.ndim != 3:
            raise ValueError(
                f"{color_space.value.upper()} images must use a three-dimensional "
                "HWC layout."
            )

        expected_channels = {
            ColorSpace.RGB: 3,
            ColorSpace.RGBA: 4,
        }[color_space]

        if pixels.shape[2] != expected_channels:
            raise ValueError(
                f"{color_space.value.upper()} images must have exactly "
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
