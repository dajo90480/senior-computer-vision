"""Validated histogram representations for computer vision applications."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

from vision_engineering.image import ImageFrame, PixelFormat

_VALID_CHANNEL_NAMES = (
    ("gray",),
    ("red", "green", "blue"),
    ("blue", "green", "red"),
)


def _validate_frame(frame: object) -> ImageFrame:
    """Validate the input image representation."""

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame.")

    return frame


def _validate_bins(value: object) -> int:
    """Validate and normalize an explicit histogram bin count."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("bins must be a positive integer.")

    normalized = int(value)

    if normalized <= 0:
        raise ValueError("bins must be positive.")

    return normalized


def _explicit_bin_edges(
    frame: ImageFrame,
    number_of_bins: int,
) -> NDArray[np.float64]:
    """Create equal-width float64 edges across the declared value range."""

    minimum = float(frame.value_range.minimum)
    maximum = float(frame.value_range.maximum)
    span = maximum - minimum

    if not np.isfinite(minimum) or not np.isfinite(maximum) or span <= 0.0:
        raise ValueError("Histogram range must have a finite positive float64 span.")

    with np.errstate(over="ignore", invalid="ignore"):
        bin_edges = np.linspace(
            minimum,
            maximum,
            number_of_bins + 1,
            dtype=np.float64,
        )

    if not np.all(np.isfinite(bin_edges)) or np.any(bin_edges[1:] <= bin_edges[:-1]):
        raise ValueError("Histogram bin edges must be finite and strictly increasing.")

    return bin_edges


def _immutable_array(values: np.ndarray) -> np.ndarray:
    """Create an independently owned array with immutable backing storage."""

    contiguous = np.ascontiguousarray(values)
    immutable = np.frombuffer(
        contiguous.tobytes(order="C"),
        dtype=contiguous.dtype,
    )

    return immutable.reshape(contiguous.shape)


def _validate_counts(value: object) -> NDArray[np.int64]:
    """Validate and normalize histogram counts."""

    if not isinstance(value, np.ndarray):
        raise TypeError("counts must be a NumPy array.")

    if value.ndim != 2:
        raise ValueError("counts must be a two-dimensional array.")

    if value.shape[0] < 1 or value.shape[1] < 1:
        raise ValueError("counts must contain at least one channel and one bin.")

    if not np.issubdtype(value.dtype, np.integer):
        raise TypeError("counts must have an integer dtype.")

    if value.dtype.kind == "u" and np.any(value > np.iinfo(np.int64).max):
        raise ValueError("counts cannot contain values greater than int64 maximum.")

    if np.any(value < 0):
        raise ValueError("counts cannot contain negative values.")

    normalized = np.asarray(value, dtype=np.int64)

    return _immutable_array(normalized)


def _validate_bin_edges(value: object) -> NDArray[np.float64]:
    """Validate and normalize histogram bin edges."""

    if not isinstance(value, np.ndarray):
        raise TypeError("bin_edges must be a NumPy array.")

    if value.ndim != 1:
        raise ValueError("bin_edges must be a one-dimensional array.")

    if value.size < 2:
        raise ValueError("bin_edges must contain at least two edges.")

    if value.dtype.kind not in "iuf":
        raise TypeError("bin_edges must contain real numeric values.")

    with np.errstate(over="ignore", invalid="ignore"):
        normalized = np.asarray(value, dtype=np.float64)

    if not np.all(np.isfinite(normalized)):
        raise ValueError("bin_edges must contain only finite values.")

    if np.any(normalized[1:] <= normalized[:-1]):
        raise ValueError("bin_edges must be strictly increasing.")

    return _immutable_array(normalized)


def _validate_channel_names(value: object) -> tuple[str, ...]:
    """Validate the supported histogram channel metadata."""

    if not isinstance(value, tuple):
        raise TypeError("channel_names must be a tuple.")

    if not all(isinstance(name, str) for name in value):
        raise TypeError("channel_names must contain strings.")

    if value not in _VALID_CHANNEL_NAMES:
        raise ValueError("channel_names do not describe a supported image format.")

    return value


def _validate_pixel_count(value: object) -> int:
    """Validate the number of spatial pixels represented by the histogram."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise TypeError("pixel_count must be a positive integer.")

    normalized = int(value)

    if normalized <= 0:
        raise ValueError("pixel_count must be positive.")

    return normalized


@dataclass(frozen=True, slots=True)
class ImageHistogram:
    """Immutable, validated per-channel image histogram."""

    counts: NDArray[np.int64]
    bin_edges: NDArray[np.float64]
    channel_names: tuple[str, ...]
    pixel_count: int

    def __post_init__(self) -> None:
        """Validate metadata and establish immutable array ownership."""

        counts = _validate_counts(self.counts)
        bin_edges = _validate_bin_edges(self.bin_edges)
        channel_names = _validate_channel_names(self.channel_names)
        pixel_count = _validate_pixel_count(self.pixel_count)

        if counts.shape[0] != len(channel_names):
            raise ValueError("counts channel dimension must match channel_names.")

        if counts.shape[1] + 1 != bin_edges.size:
            raise ValueError(
                "bin_edges must contain exactly one more element than counts bins."
            )

        for channel_counts in counts:
            channel_total = sum(int(count) for count in channel_counts)

            if channel_total != pixel_count:
                raise ValueError("Every channel histogram must sum to pixel_count.")

        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "bin_edges", bin_edges)
        object.__setattr__(self, "channel_names", channel_names)
        object.__setattr__(self, "pixel_count", pixel_count)


def compute_histogram(
    frame: ImageFrame,
    *,
    bins: int | None = None,
) -> ImageHistogram:
    """Compute a default or explicitly binned per-channel histogram."""

    frame = _validate_frame(frame)

    channel_names_by_format = {
        PixelFormat.GRAYSCALE: ("gray",),
        PixelFormat.RGB: ("red", "green", "blue"),
        PixelFormat.BGR: ("blue", "green", "red"),
        PixelFormat.RGBA: ("red", "green", "blue"),
        PixelFormat.BGRA: ("blue", "green", "red"),
    }

    channel_names = channel_names_by_format[frame.pixel_format]

    if frame.pixel_format is PixelFormat.GRAYSCALE:
        channel_values = (frame.pixels,)
    else:
        channel_values = tuple(frame.pixels[..., index] for index in range(3))

    pixel_count = frame.pixels.shape[0] * frame.pixels.shape[1]

    # Explicit binning overrides the dtype-specific default policy.
    if bins is not None:
        number_of_bins = _validate_bins(bins)
        bin_edges = _explicit_bin_edges(frame, number_of_bins)

        channel_counts = []

        for channel in channel_values:
            pixel_values = channel.reshape(-1).astype(np.float64)

            counts, _ = np.histogram(pixel_values, bins=bin_edges)

            channel_counts.append(counts)

        counts = np.stack(channel_counts, axis=0)

        return ImageHistogram(
            counts=counts,
            bin_edges=bin_edges,
            channel_names=channel_names,
            pixel_count=pixel_count,
        )

    # Default float32 policy: 256 equal-width bins.
    if frame.pixels.dtype == np.dtype(np.float32):
        minimum = float(frame.value_range.minimum)
        maximum = float(frame.value_range.maximum)
        span = maximum - minimum

        if (
            not isfinite(minimum)
            or not isfinite(maximum)
            or not isfinite(span)
            or span <= 0.0
        ):
            raise ValueError(
                "Float32 histogram range must have a finite positive span."
            )

        bin_edges = np.linspace(
            minimum,
            maximum,
            257,
            dtype=np.float64,
        )

        if not np.all(np.isfinite(bin_edges)) or np.any(
            bin_edges[1:] <= bin_edges[:-1]
        ):
            raise ValueError(
                "Float32 histogram bin edges must be finite and strictly increasing."
            )

        channel_counts = []

        for channel in channel_values:
            pixel_values = channel.reshape(-1).astype(np.float64)

            counts, _ = np.histogram(
                pixel_values,
                bins=bin_edges,
            )

            channel_counts.append(counts)

        counts = np.stack(channel_counts, axis=0)

    # Default integer policy: one bin per representable intensity.
    elif frame.pixels.dtype in (
        np.dtype(np.uint8),
        np.dtype(np.uint16),
    ):
        dtype_limits = np.iinfo(frame.pixels.dtype)

        minimum = max(dtype_limits.min, ceil(frame.value_range.minimum))

        maximum = min(dtype_limits.max, floor(frame.value_range.maximum))

        if minimum > maximum:
            raise ValueError(
                "Declared range contains no representable integer intensity."
            )

        number_of_bins = maximum - minimum + 1

        bin_edges = (
            np.arange(number_of_bins + 1, dtype=np.float64) + float(minimum) - 0.5
        )

        channel_counts = []

        for channel in channel_values:
            pixel_values = channel.reshape(-1).astype(np.int64)
            bin_indices = pixel_values - minimum

            counts = np.bincount(
                bin_indices,
                minlength=number_of_bins,
            )

            channel_counts.append(counts)

        counts = np.stack(channel_counts, axis=0)

    else:
        raise TypeError("Unsupported image dtype for histogram computation.")

    return ImageHistogram(
        counts=counts,
        bin_edges=bin_edges,
        channel_names=channel_names,
        pixel_count=pixel_count,
    )
