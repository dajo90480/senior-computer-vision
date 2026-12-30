"""Tests for image histogram representations and computation."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from vision_engineering.histograms import ImageHistogram, compute_histogram
from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange


def test_image_histogram_constructs_grayscale_histogram() -> None:
    """A valid grayscale histogram retains its values and metadata."""

    counts = np.array([[2, 0, 3]], dtype=np.int64)
    bin_edges = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)

    histogram = ImageHistogram(
        counts=counts,
        bin_edges=bin_edges,
        channel_names=("gray",),
        pixel_count=5,
    )

    np.testing.assert_array_equal(histogram.counts, counts)
    np.testing.assert_array_equal(histogram.bin_edges, bin_edges)

    assert histogram.channel_names == ("gray",)
    assert histogram.pixel_count == 5
    assert histogram.counts.shape == (1, 3)
    assert histogram.bin_edges.shape == (4,)


@pytest.mark.parametrize(
    "channel_names",
    [
        ("red", "green", "blue"),
        ("blue", "green", "red"),
    ],
    ids=["rgb", "bgr"],
)
def test_image_histogram_constructs_color_histogram(
    channel_names: tuple[str, ...],
) -> None:
    """Three-channel histograms preserve their declared channel ordering."""

    counts = np.array(
        [[2, 1], [1, 2], [0, 3]],
        dtype=np.int64,
    )
    bin_edges = np.array([0.0, 0.5, 1.0], dtype=np.float64)

    histogram = ImageHistogram(
        counts=counts,
        bin_edges=bin_edges,
        channel_names=channel_names,
        pixel_count=3,
    )

    assert histogram.channel_names == channel_names
    assert histogram.counts.shape == (3, 2)

    np.testing.assert_array_equal(histogram.counts, counts)


def test_image_histogram_normalizes_integer_counts_to_int64() -> None:
    """Integer count inputs use canonical int64 storage."""

    histogram = ImageHistogram(
        counts=np.array([[2, 3]], dtype=np.int32),
        bin_edges=np.array([0, 1, 2], dtype=np.int32),
        channel_names=("gray",),
        pixel_count=5,
    )

    assert histogram.counts.dtype == np.dtype(np.int64)
    assert histogram.bin_edges.dtype == np.dtype(np.float64)


def test_image_histogram_owns_immutable_array_storage() -> None:
    """Histogram arrays cannot be modified through caller-owned references."""

    source_counts = np.array([[2, 3]], dtype=np.uint64)
    source_edges = np.array([0.0, 1.0, 2.0], dtype=np.float64)

    histogram = ImageHistogram(
        counts=source_counts,
        bin_edges=source_edges,
        channel_names=("gray",),
        pixel_count=5,
    )

    source_counts[0, 0] = 99
    source_edges[1] = 90.0

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2, 3]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([0.0, 1.0, 2.0]),
    )

    assert not np.shares_memory(histogram.counts, source_counts)
    assert not np.shares_memory(histogram.bin_edges, source_edges)

    assert not histogram.counts.flags.writeable
    assert not histogram.bin_edges.flags.writeable

    with pytest.raises(ValueError):
        histogram.counts.setflags(write=True)

    with pytest.raises(ValueError):
        histogram.bin_edges.setflags(write=True)


def test_image_histogram_metadata_is_immutable() -> None:
    """The frozen result model rejects metadata reassignment."""

    histogram = ImageHistogram(
        counts=np.array([[2, 3]], dtype=np.int64),
        bin_edges=np.array([0.0, 1.0, 2.0]),
        channel_names=("gray",),
        pixel_count=5,
    )

    with pytest.raises(FrozenInstanceError):
        histogram.pixel_count = 10


@pytest.mark.parametrize(
    "counts",
    [
        [[2, 3]],
        np.array([2, 3], dtype=np.int64),
        np.array([[2.0, 3.0]], dtype=np.float64),
        np.array([[-1, 6]], dtype=np.int64),
    ],
    ids=[
        "non-array",
        "wrong-dimensionality",
        "non-integer-values",
        "negative-counts",
    ],
)
def test_image_histogram_rejects_invalid_counts(
    counts: object,
) -> None:
    """Histogram counts must be a valid two-dimensional integer array."""

    with pytest.raises((TypeError, ValueError)):
        ImageHistogram(
            counts=counts,
            bin_edges=np.array([0.0, 1.0, 2.0]),
            channel_names=("gray",),
            pixel_count=5,
        )


@pytest.mark.parametrize(
    "bin_edges",
    [
        [0.0, 1.0, 2.0],
        np.array([[0.0, 1.0, 2.0]]),
        np.array([0.0, np.nan, 2.0]),
        np.array([0.0, np.inf, 2.0]),
        np.array([0.0, 2.0, 1.0]),
        np.array([1.0, 1.0, 2.0]),
        np.array([], dtype=np.float64),
        np.array([0.0], dtype=np.float64),
    ],
    ids=[
        "non-array",
        "wrong-dimensionality",
        "nan",
        "infinity",
        "descending",
        "duplicate-edges",
        "empty",
        "single-edge",
    ],
)
def test_image_histogram_rejects_invalid_bin_edges(
    bin_edges: object,
) -> None:
    """Bin edges must be a finite, strictly increasing one-dimensional array."""

    with pytest.raises((TypeError, ValueError)):
        ImageHistogram(
            counts=np.array([[2, 3]], dtype=np.int64),
            bin_edges=bin_edges,
            channel_names=("gray",),
            pixel_count=5,
        )


@pytest.mark.parametrize(
    ("channel_names", "counts"),
    [
        ((), np.array([[5]], dtype=np.int64)),
        (("alpha",), np.array([[5]], dtype=np.int64)),
        (("red", "green"), np.array([[5], [5]], dtype=np.int64)),
        (
            ("red", "green", "green"),
            np.array([[5], [5], [5]], dtype=np.int64),
        ),
        (
            ("gray", "red"),
            np.array([[5], [5]], dtype=np.int64),
        ),
    ],
)
def test_image_histogram_rejects_invalid_channel_metadata(
    channel_names: tuple[str, ...],
    counts: np.ndarray,
) -> None:
    """Channel names must identify a supported histogram representation."""

    with pytest.raises((TypeError, ValueError)):
        ImageHistogram(
            counts=counts,
            bin_edges=np.array([0.0, 1.0]),
            channel_names=channel_names,
            pixel_count=5,
        )


def test_image_histogram_rejects_inconsistent_pixel_count() -> None:
    """Every channel histogram must account for exactly pixel_count pixels."""

    with pytest.raises(ValueError):
        ImageHistogram(
            counts=np.array([[2, 3]], dtype=np.int64),
            bin_edges=np.array([0.0, 1.0, 2.0]),
            channel_names=("gray",),
            pixel_count=6,
        )


def test_compute_histogram_calculates_default_uint8_grayscale_histogram() -> None:
    """Default uint8 binning creates one bin per integer intensity."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [0, 0, 1, 2],
                [2, 2, 3, 3],
            ],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.array(
        [[2, 1, 3, 2]],
        dtype=np.int64,
    )

    expected_edges = np.array(
        [-0.5, 0.5, 1.5, 2.5, 3.5],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)
    np.testing.assert_array_equal(histogram.bin_edges, expected_edges)

    assert histogram.channel_names == ("gray",)
    assert histogram.pixel_count == 8
    assert histogram.counts.sum() == 8


def test_compute_histogram_handles_nonzero_integer_minimum() -> None:
    """Integer histogram bins begin at the first declared integer."""

    frame = ImageFrame(
        pixels=np.array([[10, 10, 11, 13, 13]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10, 13),
    )

    histogram = compute_histogram(frame)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2, 1, 0, 2]], dtype=np.uint64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([9.5, 10.5, 11.5, 12.5, 13.5]),
    )


def test_compute_histogram_handles_fractional_integer_range_boundaries() -> None:
    """Only integer values inside fractional boundaries receive bins."""

    frame = ImageFrame(
        pixels=np.array([[11, 12, 12, 13]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10.2, 13.8),
    )

    histogram = compute_histogram(frame)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[1, 2, 1]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([10.5, 11.5, 12.5, 13.5]),
    )


def test_compute_histogram_calculates_default_uint16_histogram() -> None:
    """Default uint16 binning creates exact discrete intensity bins."""

    frame = ImageFrame(
        pixels=np.array(
            [[65530, 65530, 65532, 65534, 65534, 65535, 65535, 65535]],
            dtype=np.uint16,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(65530, 65535),
    )

    histogram = compute_histogram(frame)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2, 0, 1, 0, 2, 3]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array(
            [65529.5, 65530.5, 65531.5, 65532.5, 65533.5, 65534.5, 65535.5],
            dtype=np.float64,
        ),
    )

    assert histogram.pixel_count == 8
    assert histogram.counts.dtype == np.dtype(np.int64)


def test_compute_histogram_calculates_default_float32_histogram() -> None:
    """Float32 images use 256 equal-width bins over the declared range."""

    frame = ImageFrame(
        pixels=np.array(
            [[-1.0, -0.5, 0.0, 0.5, 1.0]],
            dtype=np.float32,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(-1.0, 1.0),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.zeros((1, 256), dtype=np.int64)
    expected_counts[0, [0, 64, 128, 192, 255]] = 1

    expected_edges = np.linspace(-1.0, 1.0, 257, dtype=np.float64)

    np.testing.assert_array_equal(histogram.counts, expected_counts)
    np.testing.assert_array_equal(histogram.bin_edges, expected_edges)

    assert histogram.counts.dtype == np.dtype(np.int64)
    assert histogram.bin_edges.dtype == np.dtype(np.float64)
    assert histogram.channel_names == ("gray",)
    assert histogram.pixel_count == 5
    assert histogram.counts.sum() == histogram.pixel_count


def test_compute_histogram_float32_uses_nonzero_declared_range() -> None:
    """Float32 histogram edges span the complete declared value range."""

    frame = ImageFrame(
        pixels=np.array(
            [[10.0, 35.0, 60.0, 85.0, 110.0]],
            dtype=np.float32,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10.0, 110.0),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.zeros((1, 256), dtype=np.int64)
    expected_counts[0, [0, 64, 128, 192, 255]] = 1

    expected_edges = np.linspace(10.0, 110.0, 257, dtype=np.float64)

    np.testing.assert_array_equal(histogram.counts, expected_counts)
    np.testing.assert_array_equal(histogram.bin_edges, expected_edges)

    assert histogram.bin_edges[0] == 10.0
    assert histogram.bin_edges[-1] == 110.0
    assert np.all(np.diff(histogram.bin_edges) > 0)
    assert histogram.pixel_count == 5


@pytest.mark.parametrize(
    ("pixel_format", "expected_names"),
    [
        (PixelFormat.RGB, ("red", "green", "blue")),
        (PixelFormat.BGR, ("blue", "green", "red")),
    ],
    ids=["rgb", "bgr"],
)
def test_compute_histogram_preserves_color_channel_order(
    pixel_format: PixelFormat,
    expected_names: tuple[str, ...],
) -> None:
    """Color histograms preserve the source channel ordering."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [[0, 1, 2], [1, 1, 0]],
                [[2, 0, 0], [2, 2, 1]],
            ],
            dtype=np.uint8,
        ),
        pixel_format=pixel_format,
        value_range=PixelValueRange(0, 2),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.array(
        [
            [1, 1, 2],
            [1, 2, 1],
            [2, 1, 1],
        ],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([-0.5, 0.5, 1.5, 2.5]),
    )

    assert histogram.channel_names == expected_names
    assert histogram.pixel_count == 4
    assert histogram.counts.shape == (3, 3)
    assert np.all(histogram.counts.sum(axis=1) == 4)


@pytest.mark.parametrize(
    ("pixel_format", "expected_names"),
    [
        (PixelFormat.RGBA, ("red", "green", "blue")),
        (PixelFormat.BGRA, ("blue", "green", "red")),
    ],
    ids=["rgba", "bgra"],
)
def test_compute_histogram_excludes_alpha_channel(
    pixel_format: PixelFormat,
    expected_names: tuple[str, ...],
) -> None:
    """Alpha values never contribute to color intensity histograms."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [[0, 1, 2, 0], [1, 1, 0, 1]],
                [[2, 0, 0, 2], [2, 2, 1, 0]],
            ],
            dtype=np.uint8,
        ),
        pixel_format=pixel_format,
        value_range=PixelValueRange(0, 2),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.array(
        [
            [1, 1, 2],
            [1, 2, 1],
            [2, 1, 1],
        ],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)

    assert histogram.channel_names == expected_names
    assert histogram.counts.shape == (3, 3)
    assert histogram.pixel_count == 4
    assert np.all(histogram.counts.sum(axis=1) == 4)


@pytest.mark.parametrize("pixel_format", list(PixelFormat))
@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_compute_histogram_supports_all_image_representations(
    pixel_format: PixelFormat,
    dtype: type,
) -> None:
    """Histograms support every established image format and dtype."""

    channel_names_by_format = {
        PixelFormat.GRAYSCALE: ("gray",),
        PixelFormat.RGB: ("red", "green", "blue"),
        PixelFormat.BGR: ("blue", "green", "red"),
        PixelFormat.RGBA: ("red", "green", "blue"),
        PixelFormat.BGRA: ("blue", "green", "red"),
    }

    channel_names = channel_names_by_format[pixel_format]

    if dtype is np.float32:
        value_range = PixelValueRange(0.0, 1.0)

        channel_planes = (
            np.array([[0.0, 0.0], [0.25, 0.25]], dtype=dtype),
            np.array([[0.25, 0.5], [0.25, 0.5]], dtype=dtype),
            np.array([[1.0, 0.5], [1.0, 0.5]], dtype=dtype),
        )

        alpha_plane = np.array(
            [[0.0, 0.25], [0.5, 1.0]],
            dtype=dtype,
        )

        expected_counts = np.zeros((3, 256), dtype=np.int64)
        expected_counts[0, [0, 64]] = [2, 2]
        expected_counts[1, [64, 128]] = [2, 2]
        expected_counts[2, [128, 255]] = [2, 2]

        expected_bin_count = 256

    else:
        value_range = PixelValueRange(0, 3)

        channel_planes = (
            np.array([[0, 0], [1, 1]], dtype=dtype),
            np.array([[1, 2], [1, 2]], dtype=dtype),
            np.array([[3, 2], [3, 2]], dtype=dtype),
        )

        alpha_plane = np.array(
            [[0, 1], [2, 3]],
            dtype=dtype,
        )

        expected_counts = np.array(
            [
                [2, 2, 0, 0],
                [0, 2, 2, 0],
                [0, 0, 2, 2],
            ],
            dtype=np.int64,
        )

        expected_bin_count = 4

    if pixel_format is PixelFormat.GRAYSCALE:
        pixels = channel_planes[0]
        expected_counts = expected_counts[:1]

    else:
        stored_channels = list(channel_planes)

        if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
            stored_channels.append(alpha_plane)

        pixels = np.stack(stored_channels, axis=-1)

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    original_pixels = frame.pixels.copy()

    histogram = compute_histogram(frame)

    np.testing.assert_array_equal(
        histogram.counts,
        expected_counts,
    )

    assert histogram.channel_names == channel_names
    assert histogram.pixel_count == 4
    assert histogram.counts.shape == (len(channel_names), expected_bin_count)

    assert histogram.counts.dtype == np.dtype(np.int64)
    assert histogram.bin_edges.dtype == np.dtype(np.float64)

    assert np.all(histogram.counts.sum(axis=1) == 4)

    np.testing.assert_array_equal(frame.pixels, original_pixels)


def test_compute_histogram_counts_colors_in_fully_transparent_pixels() -> None:
    """Transparent pixels contribute their stored color intensities."""

    frame = ImageFrame(
        pixels=np.array(
            [[[3, 2, 1, 0], [0, 1, 2, 0]]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.RGBA,
        value_range=PixelValueRange(0, 3),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.array(
        [
            [1, 0, 0, 1],
            [0, 1, 1, 0],
            [0, 1, 1, 0],
        ],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)

    assert histogram.channel_names == ("red", "green", "blue")
    assert histogram.pixel_count == 2
    assert histogram.counts.sum(axis=1).tolist() == [2, 2, 2]


def test_compute_histogram_uses_explicit_integer_bin_count() -> None:
    """Explicit bins override the default discrete integer histogram."""

    frame = ImageFrame(
        pixels=np.array([[0, 1, 2, 3]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    histogram = compute_histogram(frame, bins=2)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2, 2]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([0.0, 1.5, 3.0], dtype=np.float64),
    )

    assert histogram.pixel_count == 4


def test_compute_histogram_includes_explicit_rightmost_edge() -> None:
    """Internal edges enter the bin to their right; the final edge is included."""

    frame = ImageFrame(
        pixels=np.array([[0.0, 0.25, 0.5, 0.75, 1.0]], dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.0, 1.0),
    )

    histogram = compute_histogram(frame, bins=4)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[1, 1, 1, 2]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
    )

    assert histogram.counts.sum() == 5


def test_compute_histogram_supports_one_bin_per_color_channel() -> None:
    """One explicit bin accounts for every spatial pixel in each channel."""

    frame = ImageFrame(
        pixels=np.array(
            [[[0, 1, 2], [3, 2, 1]]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.RGB,
        value_range=PixelValueRange(0, 3),
    )

    histogram = compute_histogram(frame, bins=1)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2], [2], [2]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([0.0, 3.0]),
    )

    assert histogram.channel_names == ("red", "green", "blue")
    assert np.all(histogram.counts.sum(axis=1) == 2)


def test_compute_histogram_uses_explicit_bins_for_nonzero_range() -> None:
    """Explicit bin edges span the nonzero declared intensity range."""

    frame = ImageFrame(
        pixels=np.array([[10, 20, 30, 40, 50]], dtype=np.uint16),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10, 50),
    )

    histogram = compute_histogram(frame, bins=2)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2, 3]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([10.0, 30.0, 50.0]),
    )


def test_compute_histogram_accepts_numpy_integer_bin_count() -> None:
    """NumPy integer scalars are valid explicit bin counts."""

    frame = ImageFrame(
        pixels=np.array([[0, 1, 2, 3]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    histogram = compute_histogram(frame, bins=np.int64(2))

    assert histogram.counts.shape == (1, 2)
    assert histogram.counts.sum() == 4


@pytest.mark.parametrize(
    "bins",
    [
        True,
        False,
        np.bool_(True),
        2.0,
        "2",
        1 + 2j,
        np.array(2),
        np.array([2]),
    ],
    ids=[
        "true",
        "false",
        "numpy-bool",
        "float",
        "string",
        "complex",
        "zero-dimensional-array",
        "one-dimensional-array",
    ],
)
def test_compute_histogram_rejects_invalid_bin_types(bins: object) -> None:
    """Explicit bin counts must be integer scalars, not arbitrary values."""

    frame = ImageFrame(
        pixels=np.array([[0, 1, 2, 3]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    with pytest.raises(TypeError):
        compute_histogram(frame, bins=bins)  # type: ignore[arg-type]


@pytest.mark.parametrize("bins", [0, -1, -10])
def test_compute_histogram_rejects_nonpositive_bin_counts(
    bins: int,
) -> None:
    """Explicit bin counts must be greater than zero."""

    frame = ImageFrame(
        pixels=np.array([[0, 1, 2, 3]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    with pytest.raises(ValueError, match="positive"):
        compute_histogram(frame, bins=bins)


@pytest.mark.parametrize(
    "channel_names",
    [
        None,
        "gray",
        ["gray"],
        (1,),
    ],
)
def test_image_histogram_rejects_invalid_channel_name_types(
    channel_names: object,
) -> None:
    """Channel metadata must be a tuple of supported string names."""

    with pytest.raises(TypeError):
        ImageHistogram(
            counts=np.array([[5]], dtype=np.int64),
            bin_edges=np.array([0.0, 1.0]),
            channel_names=channel_names,
            pixel_count=5,
        )


def test_image_histogram_rejects_channel_dimension_mismatch() -> None:
    """The counts channel dimension must match the channel metadata."""

    with pytest.raises(ValueError, match="channel dimension"):
        ImageHistogram(
            counts=np.array([[5], [5]], dtype=np.int64),
            bin_edges=np.array([0.0, 1.0]),
            channel_names=("red", "green", "blue"),
            pixel_count=5,
        )


def test_image_histogram_rejects_bin_dimension_mismatch() -> None:
    """The number of bin edges must equal the number of bins plus one."""

    with pytest.raises(ValueError, match="one more element"):
        ImageHistogram(
            counts=np.array([[2, 3]], dtype=np.int64),
            bin_edges=np.array([0.0, 1.0, 2.0, 3.0]),
            channel_names=("gray",),
            pixel_count=5,
        )


@pytest.mark.parametrize(
    "pixel_count",
    [
        True,
        np.bool_(True),
        5.0,
        "5",
        np.array(5),
    ],
)
def test_image_histogram_rejects_invalid_pixel_count_types(
    pixel_count: object,
) -> None:
    """Pixel count must be a Python or NumPy integer scalar."""

    with pytest.raises(TypeError):
        ImageHistogram(
            counts=np.array([[2, 3]], dtype=np.int64),
            bin_edges=np.array([0.0, 1.0, 2.0]),
            channel_names=("gray",),
            pixel_count=pixel_count,
        )


@pytest.mark.parametrize("pixel_count", [0, -1])
def test_image_histogram_rejects_nonpositive_pixel_counts(
    pixel_count: int,
) -> None:
    """A histogram must represent a positive number of spatial pixels."""

    with pytest.raises(ValueError, match="positive"):
        ImageHistogram(
            counts=np.array([[0, 0]], dtype=np.int64),
            bin_edges=np.array([0.0, 1.0, 2.0]),
            channel_names=("gray",),
            pixel_count=pixel_count,
        )


def test_image_histogram_rejects_counts_exceeding_int64_capacity() -> None:
    """Unsigned counts must fit the canonical int64 representation."""

    counts = np.array(
        [[np.iinfo(np.uint64).max]],
        dtype=np.uint64,
    )

    with pytest.raises(ValueError, match="int64 maximum"):
        ImageHistogram(
            counts=counts,
            bin_edges=np.array([0.0, 1.0]),
            channel_names=("gray",),
            pixel_count=1,
        )


def test_image_histogram_rejects_boolean_counts() -> None:
    """Boolean arrays are not valid histogram count representations."""

    with pytest.raises(TypeError, match="integer dtype"):
        ImageHistogram(
            counts=np.array([[True, False]], dtype=np.bool_),
            bin_edges=np.array([0.0, 1.0, 2.0]),
            channel_names=("gray",),
            pixel_count=1,
        )


def test_image_histogram_rejects_complex_bin_edges() -> None:
    """Histogram bin boundaries must be real-valued."""

    with pytest.raises(TypeError, match="real numeric"):
        ImageHistogram(
            counts=np.array([[2, 3]], dtype=np.int64),
            bin_edges=np.array([0.0 + 0.0j, 1.0 + 0.0j, 2.0 + 0.0]),
            channel_names=("gray",),
            pixel_count=5,
        )


def test_compute_histogram_handles_constant_integer_image() -> None:
    """All pixels with the same integer intensity accumulate in one bin."""

    frame = ImageFrame(
        pixels=np.full((2, 3), 5, dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 10),
    )

    histogram = compute_histogram(frame)

    expected = np.zeros((1, 11), dtype=np.int64)
    expected[0, 5] = 6

    np.testing.assert_array_equal(histogram.counts, expected)

    assert histogram.counts.sum() == 6
    assert histogram.pixel_count == 6


def test_compute_histogram_handles_constant_float32_image() -> None:
    """A constant float32 image produces one populated default bin."""

    frame = ImageFrame(
        pixels=np.full((1, 3), 0.5, dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.0, 1.0),
    )

    histogram = compute_histogram(frame)

    expected = np.zeros((1, 256), dtype=np.int64)
    expected[0, 128] = 3

    np.testing.assert_array_equal(histogram.counts, expected)

    assert histogram.counts.sum() == 3
    assert histogram.pixel_count == 3


@pytest.mark.parametrize("pixel_format", list(PixelFormat))
@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16, np.float32],
    ids=["uint8", "uint16", "float32"],
)
def test_compute_histogram_conserves_counts_with_explicit_bins(
    pixel_format: PixelFormat, dtype: type
) -> None:
    """Every color channel accounts for exactly the spatial pixel count."""

    if dtype is np.float32:
        base = np.array(
            [[0.0, 0.25], [0.75, 1.0]],
            dtype=dtype,
        )
        value_range = PixelValueRange(0.0, 1.0)
    else:
        base = np.array(
            [[0, 1], [2, 3]],
            dtype=dtype,
        )
        value_range = PixelValueRange(0, 3)

    channel_planes = (
        base,
        np.flip(base, axis=1).copy(),
        np.flip(base, axis=0).copy(),
    )

    expected_names = {
        PixelFormat.GRAYSCALE: ("gray",),
        PixelFormat.RGB: ("red", "green", "blue"),
        PixelFormat.BGR: ("blue", "green", "red"),
        PixelFormat.RGBA: ("red", "green", "blue"),
        PixelFormat.BGRA: ("blue", "green", "red"),
    }

    if pixel_format is PixelFormat.GRAYSCALE:
        pixels = base
    else:
        stored_channels = list(channel_planes)

        if pixel_format in (PixelFormat.RGBA, PixelFormat.BGRA):
            stored_channels.append(np.flip(base, axis=1).copy())

        pixels = np.stack(stored_channels, axis=-1)

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    histogram = compute_histogram(frame, bins=2)

    number_of_channels = len(expected_names[pixel_format])

    assert histogram.counts.shape == (number_of_channels, 2)
    assert histogram.channel_names == expected_names[pixel_format]
    assert histogram.pixel_count == 4

    np.testing.assert_array_equal(
        histogram.counts.sum(axis=1), np.full(number_of_channels, 4, dtype=np.int64)
    )


@pytest.mark.parametrize(
    "bins",
    [None, 256],
    ids=["default-binning", "explicit-binning"],
)
def test_compute_histogram_rejects_float32_ranges_with_duplicate_edges(
    bins: int | None,
) -> None:
    """Histogram construction rejects ranges without distinct float64 edges."""

    frame = ImageFrame(
        pixels=np.array([[2**60]], dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(2**60, 2**60 + 512),
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        if bins is None:
            compute_histogram(frame)
        else:
            compute_histogram(frame, bins=bins)


@pytest.mark.parametrize(
    "frame",
    [
        None,
        object(),
        np.zeros((2, 2), dtype=np.uint8),
    ],
)
def test_compute_histogram_rejects_non_image_frame(frame) -> None:
    """Non-ImageFrame inputs are rejected before histogram computation."""

    with pytest.raises(TypeError):
        compute_histogram(frame)


def test_compute_histogram_calculates_exact_explicit_color_channel_counts() -> None:
    """Explicit binning computes the correct distribution for every RGB channel."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [[0, 0, 1], [1, 2, 3], [2, 4, 5]],
                [[3, 6, 7], [4, 8, 2], [8, 8, 4]],
            ],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.RGB,
        value_range=PixelValueRange(0, 8),
    )

    histogram = compute_histogram(frame, bins=4)

    expected_counts = np.array(
        [
            [2, 2, 1, 1],
            [1, 1, 1, 3],
            [1, 2, 2, 1],
        ],
        dtype=np.int64,
    )

    expected_edges = np.array(
        [0.0, 2.0, 4.0, 6.0, 8.0],
        dtype=np.float64,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)
    np.testing.assert_array_equal(histogram.bin_edges, expected_edges)

    assert histogram.channel_names == ("red", "green", "blue")
    assert histogram.pixel_count == 6
    assert np.all(histogram.counts.sum(axis=1) == 6)


@pytest.mark.parametrize(
    "dtype",
    [np.uint8, np.uint16],
    ids=["uint8-full-range", "uint16-full-range"],
)
def test_compute_histogram_covers_full_integer_dtype_range(dtype: type) -> None:
    """Default integer binning covers every representable intensity."""

    maximum = int(np.iinfo(dtype).max)
    midpoint = maximum // 2

    frame = ImageFrame(
        pixels=np.array([[0, midpoint, maximum]], dtype=dtype),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, maximum),
    )

    histogram = compute_histogram(frame)

    expected_counts = np.zeros((1, maximum + 1), dtype=np.int64)
    expected_counts[0, [0, midpoint, maximum]] = 1

    np.testing.assert_array_equal(histogram.counts, expected_counts)

    assert histogram.counts.shape == (1, maximum + 1)
    assert histogram.bin_edges.size == maximum + 2
    assert histogram.bin_edges[0] == -0.5
    assert histogram.bin_edges[-1] == maximum + 0.5
    assert histogram.pixel_count == 3
    assert histogram.counts.sum() == 3


def test_compute_histogram_uses_explicit_float32_bins_for_nonzero_range() -> None:
    """Explicit float32 bins span a nonzero declared intensity range."""

    frame = ImageFrame(
        pixels=np.array([[10.0, 20.0, 30.0, 40.0, 50.0]], dtype=np.float32),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(10.0, 50.0),
    )

    histogram = compute_histogram(frame, bins=2)

    np.testing.assert_array_equal(
        histogram.counts,
        np.array([[2, 3]], dtype=np.int64),
    )

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([10.0, 30.0, 50.0], dtype=np.float64),
    )

    assert histogram.pixel_count == 5
    assert histogram.channel_names == ("gray",)


@pytest.mark.parametrize(
    "bins",
    [None, 2],
    ids=["default-binning", "explicit-binning"],
)
def test_compute_histogram_returns_immutable_arrays(
    bins: int | None,
) -> None:
    """Computed histogram arrays have immutable backing storage."""

    frame = ImageFrame(
        pixels=np.array([[0, 1, 2, 3]], dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    histogram = compute_histogram(frame, bins=bins)

    assert not histogram.counts.flags.writeable
    assert not histogram.bin_edges.flags.writeable

    with pytest.raises(ValueError):
        histogram.counts[0, 0] = 99

    with pytest.raises(ValueError):
        histogram.bin_edges[0] = 99.0

    with pytest.raises(ValueError):
        histogram.counts.setflags(write=True)

    with pytest.raises(ValueError):
        histogram.bin_edges.setflags(write=True)


@pytest.mark.parametrize(
    "shape",
    [(0, 1), (1, 0), (0, 0)],
    ids=["zero-channels", "zero-bins", "zero-channels-and-bins"],
)
def test_image_histogram_rejects_empty_count_dimensions(
    shape: tuple[int, int],
) -> None:
    """Histogram counts must contain at least one channel and one bin."""

    with pytest.raises(
        ValueError,
        match="at least one channel and one bin",
    ):
        ImageHistogram(
            counts=np.empty(shape, dtype=np.int64),
            bin_edges=np.array([0.0, 1.0]),
            channel_names=("gray",),
            pixel_count=1,
        )


def test_compute_histogram_preserves_explicit_bgr_channel_order() -> None:
    """Explicit BGR histograms retain blue-green-red storage ordering."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [[0, 0, 1], [1, 2, 3], [2, 4, 5]],
                [[3, 6, 7], [4, 8, 2], [8, 8, 4]],
            ],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.BGR,
        value_range=PixelValueRange(0, 8),
    )

    histogram = compute_histogram(frame, bins=4)

    expected_counts = np.array(
        [
            [2, 2, 1, 1],
            [1, 1, 1, 3],
            [1, 2, 2, 1],
        ],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)

    assert histogram.bin_edges.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert histogram.channel_names == ("blue", "green", "red")
    assert histogram.pixel_count == 6


@pytest.mark.parametrize(
    ("pixel_format", "expected_names"),
    [
        (PixelFormat.RGBA, ("red", "green", "blue")),
        (PixelFormat.BGRA, ("blue", "green", "red")),
    ],
    ids=["rgba", "bgra"],
)
def test_compute_histogram_excludes_alpha_with_explicit_bins(
    pixel_format: PixelFormat,
    expected_names: tuple[str, ...],
) -> None:
    """Explicit color histograms exclude alpha but count transparent colors."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [[0, 4, 8, 8], [2, 6, 0, 0]],
                [[4, 0, 6, 8], [8, 8, 2, 0]],
            ],
            dtype=np.uint8,
        ),
        pixel_format=pixel_format,
        value_range=PixelValueRange(0, 8),
    )

    histogram = compute_histogram(frame, bins=2)

    expected_counts = np.array(
        [
            [2, 2],
            [1, 3],
            [2, 2],
        ],
        dtype=np.int64,
    )

    np.testing.assert_array_equal(histogram.counts, expected_counts)

    np.testing.assert_array_equal(
        histogram.bin_edges,
        np.array([0.0, 4.0, 8.0], dtype=np.float64),
    )

    assert histogram.channel_names == expected_names
    assert histogram.counts.shape == (3, 2)
    assert histogram.pixel_count == 4
    assert np.all(histogram.counts.sum(axis=1) == 4)


@pytest.mark.parametrize(
    "bins",
    [None, 2],
    ids=["default-binning", "explicit-binning"],
)
def test_compute_histogram_arrays_do_not_share_memory_with_source(
    bins: int | None,
) -> None:
    """Computed histogram arrays use independent storage from source pixels."""

    frame = ImageFrame(
        pixels=np.array(
            [[0, 1, 2], [3, 2, 1]],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 3),
    )

    original_pixels = frame.pixels.copy()
    histogram = compute_histogram(frame, bins=bins)

    assert not np.shares_memory(histogram.counts, frame.pixels)
    assert not np.shares_memory(histogram.bin_edges, frame.pixels)

    np.testing.assert_array_equal(frame.pixels, original_pixels)
