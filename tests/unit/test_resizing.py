"""Tests for deterministic image resizing and resampling."""

import numpy as np
import pytest

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange
from vision_engineering.resizing import ResamplingMethod, resize_image


@pytest.mark.parametrize(
    ("method", "expected_value"),
    [
        (ResamplingMethod.NEAREST, "nearest"),
        (ResamplingMethod.BILINEAR, "bilinear"),
        (ResamplingMethod.BICUBIC, "bicubic"),
        (ResamplingMethod.LANCZOS, "lanczos"),
    ],
)
def test_resampling_method_exposes_stable_public_values(
    method: ResamplingMethod,
    expected_value: str,
) -> None:
    """The public enum exposes stable, backend-independent values."""

    assert method.value == expected_value


def test_resize_image_preserves_nearest_neighbor_source_values() -> None:
    """Nearest-neighbor resizing does not invent new pixel values."""

    pixels = np.array(
        [
            [0, 64],
            [128, 255],
        ],
        dtype=np.uint8,
    )

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    resized = resize_image(
        frame,
        width=4,
        height=4,
        resampling=ResamplingMethod.NEAREST,
    )

    assert resized.pixels.shape == (4, 4)
    assert resized.pixels.dtype == np.uint8
    assert resized.pixel_format is PixelFormat.GRAYSCALE
    assert resized.value_range == frame.value_range
    assert np.isin(resized.pixels, pixels).all()


def test_resize_image_identity_dimensions_preserve_pixels_and_ownership() -> None:
    """Identity-size resizing preserves pixels but creates independent storage."""

    pixels = np.array(
        [
            [12, 48, 96],
            [141, 192, 240],
        ],
        dtype=np.uint8,
    )

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    resized = resize_image(
        frame,
        width=frame.width,
        height=frame.height,
        resampling=ResamplingMethod.LANCZOS,
    )

    np.testing.assert_array_equal(resized.pixels, frame.pixels)

    assert resized is not frame
    assert not np.shares_memory(resized.pixels, frame.pixels)
    assert not resized.pixels.flags.writeable


@pytest.mark.parametrize(
    "pixel_format",
    list(PixelFormat),
)
@pytest.mark.parametrize(
    ("dtype", "value_range"),
    [
        (np.uint8, PixelValueRange(0, 255)),
        (np.uint16, PixelValueRange(0, 65535)),
        (np.float32, PixelValueRange(0.0, 1.0)),
    ],
    ids=["uint8", "uint16", "float32"],
)
@pytest.mark.parametrize(
    "resampling",
    list(ResamplingMethod),
)
def test_resize_image_supports_every_pixel_format_dtype_and_method(
    pixel_format: PixelFormat,
    dtype: type,
    value_range: PixelValueRange,
    resampling: ResamplingMethod,
) -> None:
    """Every supported image representation works with every resampling method."""

    channel_counts = {
        PixelFormat.GRAYSCALE: 1,
        PixelFormat.RGB: 3,
        PixelFormat.BGR: 3,
        PixelFormat.RGBA: 4,
        PixelFormat.BGRA: 4,
    }

    channels = channel_counts[pixel_format]

    shape = (4, 5) if pixel_format is PixelFormat.GRAYSCALE else (4, 5, channels)

    pixel_count = int(np.prod(shape))

    if dtype is np.float32:
        pixels = np.linspace(
            0.0,
            1.0,
            num=pixel_count,
            dtype=np.float32,
        ).reshape(shape)

    else:
        pixels = np.arange(pixel_count, dtype=np.uint32).reshape(shape).astype(dtype)

    frame = ImageFrame(
        pixels=pixels, pixel_format=pixel_format, value_range=value_range
    )

    resized = resize_image(frame, width=7, height=3, resampling=resampling)

    expected_shape = (
        (3, 7) if pixel_format is PixelFormat.GRAYSCALE else (3, 7, channels)
    )

    assert resized.pixels.shape == expected_shape
    assert resized.pixels.dtype == np.dtype(dtype)
    assert resized.pixel_format is pixel_format
    assert resized.value_range == value_range

    assert np.isfinite(resized.pixels).all()
    assert resized.pixels.min() >= value_range.minimum
    assert resized.pixels.max() <= value_range.maximum


@pytest.fixture
def grayscale_frame() -> ImageFrame:
    """Provide a deterministic grayscale image for validation tests."""

    return ImageFrame(
        pixels=np.array(
            [
                [0, 64, 128],
                [32, 160, 255],
            ],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )


@pytest.mark.parametrize(
    ("dimension", "invalid_value"),
    [
        ("width", 2.5),
        ("width", "3"),
        ("width", True),
        ("width", np.bool_(True)),
        ("height", 2.5),
        ("height", "3"),
        ("height", False),
        ("height", np.bool_(False)),
    ],
)
def test_resize_image_rejects_non_integer_dimensions(
    grayscale_frame: ImageFrame,
    dimension: str,
    invalid_value: object,
) -> None:
    """Dimensions must be integers, excluding boolean values."""

    arguments = {
        "width": 4,
        "height": 3,
        "resampling": ResamplingMethod.NEAREST,
    }
    arguments[dimension] = invalid_value

    with pytest.raises(TypeError):
        resize_image(grayscale_frame, **arguments)


@pytest.mark.parametrize(
    ("dimension", "invalid_value"),
    [("width", 0), ("width", -1), ("height", 0), ("height", -1)],
)
def test_resize_image_rejects_non_positive_dimensions(
    grayscale_frame: ImageFrame,
    dimension: str,
    invalid_value: int,
) -> None:
    """Both target dimensions must be strictly positive."""

    arguments = {
        "width": 4,
        "height": 3,
        "resampling": ResamplingMethod.NEAREST,
    }
    arguments[dimension] = invalid_value

    with pytest.raises(ValueError):
        resize_image(grayscale_frame, **arguments)


def test_resize_image_accepts_numpy_integer_dimensions(
    grayscale_frame: ImageFrame,
) -> None:
    """NumPy integer scalars are valid target dimensions."""

    resized = resize_image(
        grayscale_frame,
        width=np.int64(4),
        height=np.int32(3),
        resampling=ResamplingMethod.NEAREST,
    )

    assert resized.pixels.shape == (3, 4)


@pytest.mark.parametrize(
    "invalid_frame",
    [None, np.zeros((2, 3), dtype=np.uint8)],
)
def test_resize_image_rejects_invalid_frame_types(
    invalid_frame: object,
) -> None:
    """Resizing requires a validated ImageFrame."""

    with pytest.raises(TypeError):
        resize_image(
            invalid_frame,
            width=4,
            height=3,
            resampling=ResamplingMethod.NEAREST,
        )


@pytest.mark.parametrize(
    "invalid_method",
    ["nearest", "bilinear", None],
)
def test_resize_image_rejects_non_enum_resampling_methods(
    grayscale_frame: ImageFrame, invalid_method: object
) -> None:
    """Callers must use the project-owned resampling enum."""

    with pytest.raises(TypeError):
        resize_image(
            grayscale_frame,
            width=4,
            height=3,
            resampling=invalid_method,
        )


@pytest.mark.parametrize(
    ("pixels", "expected_center"),
    [
        (
            [[0, 0], [0, 2]],
            0,
        ),
        (
            [[1, 1], [1, 3]],
            2,
        ),
    ],
    ids=["half-rounds-to-even-zero", "half-rounds-to-even-two"],
)
def test_resize_image_uses_round_to_nearest_ties_to_even(
    pixels: list[list[int]],
    expected_center: int,
) -> None:
    """Integer output uses NumPy round-to-nearest, ties-to-even semantics."""

    frame = ImageFrame(
        pixels=np.array(pixels, dtype=np.uint8),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 255),
    )

    resized = resize_image(
        frame,
        width=3,
        height=3,
        resampling=ResamplingMethod.BILINEAR,
    )

    assert resized.pixels[1, 1] == expected_center


def test_resize_image_bilinear_interpolation_matches_known_center_value() -> None:
    """Bilinear interpolation averages the four contributing center pixels."""

    pixels = np.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.0, 1.0),
    )

    resized = resize_image(
        frame,
        width=3,
        height=3,
        resampling=ResamplingMethod.BILINEAR,
    )

    assert resized.pixels[1, 1] == pytest.approx(0.25, abs=1e-6)
    assert resized.pixels.dtype == np.float32


def test_resize_image_nearest_preserves_categorical_label_values() -> None:
    """Nearest-neighbor resizing does not invent categorical labels."""

    labels = np.array(
        [
            [0, 2, 7],
            [7, 2, 0],
        ],
        dtype=np.uint8,
    )

    frame = ImageFrame(
        pixels=labels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 7),
    )

    resized = resize_image(
        frame,
        width=9,
        height=6,
        resampling=ResamplingMethod.NEAREST,
    )

    assert set(np.unique(resized.pixels)).issubset(set(np.unique(labels)))


@pytest.mark.parametrize(
    ("dtype", "value_range", "pixels"),
    [
        (
            np.uint8,
            PixelValueRange(0, 255),
            [[20, 220], [80, 180]],
        ),
        (
            np.uint16,
            PixelValueRange(0, 65535),
            [[1000, 60000], [15000, 45000]],
        ),
        (
            np.float32,
            PixelValueRange(0.0, 1.0),
            [[0.1, 0.9], [0.3, 0.7]],
        ),
    ],
    ids=["uint8", "uint16", "float32"],
)
def test_resize_image_preserves_declared_value_range(
    dtype: type,
    value_range: PixelValueRange,
    pixels: list[list[int | float]],
) -> None:
    """Resampling never produces pixels outside the declared value range."""

    frame = ImageFrame(
        pixels=np.array(pixels, dtype=dtype),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=value_range,
    )

    resized = resize_image(
        frame,
        width=11,
        height=9,
        resampling=ResamplingMethod.LANCZOS,
    )

    assert resized.pixels.min() >= value_range.minimum
    assert resized.pixels.max() <= value_range.maximum
    assert resized.value_range == value_range
    assert resized.pixels.dtype == np.dtype(dtype)
    assert np.isfinite(resized.pixels).all()


def test_resize_image_does_not_normalize_uint16_values() -> None:
    """Resizing preserves the original uint16 numerical scale."""

    pixels = np.array(
        [
            [1000, 2000],
            [3000, 4000],
        ],
        dtype=np.uint16,
    )

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0, 65535),
    )

    resized = resize_image(
        frame,
        width=3,
        height=3,
        resampling=ResamplingMethod.BILINEAR,
    )

    assert resized.pixels[1, 1] == 2500
    assert resized.pixels.dtype == np.uint16
    assert resized.pixels.max() > 255


def _make_alpha_edge_frame(
    pixel_format: PixelFormat,
    dtype: type,
    value_range: PixelValueRange,
) -> ImageFrame:
    """Create a transparent-red to opaque-blue image."""

    red_index = 0 if pixel_format is PixelFormat.RGBA else 2
    blue_index = 2 if pixel_format is PixelFormat.RGBA else 0

    pixels = np.full(
        (1, 2, 4),
        value_range.minimum,
        dtype=dtype,
    )

    # Fully transparent red pixel.
    pixels[0, 0, red_index] = value_range.maximum

    # Fully opaque blue pixel.
    pixels[0, 1, blue_index] = value_range.maximum
    pixels[0, 1, 3] = value_range.maximum

    return ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )


@pytest.mark.parametrize(
    "pixel_format",
    [PixelFormat.RGBA, PixelFormat.BGRA],
)
@pytest.mark.parametrize(
    ("dtype", "value_range"),
    [
        (np.uint8, PixelValueRange(0, 255)),
        (np.uint16, PixelValueRange(0, 65535)),
        (np.float32, PixelValueRange(0.0, 1.0)),
    ],
    ids=["uint8", "uint16", "float32"],
)
def test_resize_image_nearest_preserves_transparent_source_colors(
    pixel_format: PixelFormat,
    dtype: type,
    value_range: PixelValueRange,
) -> None:
    """Nearest-neighbor preserves complete source pixels without premultiplication."""

    frame = _make_alpha_edge_frame(
        pixel_format,
        dtype,
        value_range,
    )

    resized = resize_image(
        frame,
        width=4,
        height=2,
        resampling=ResamplingMethod.NEAREST,
    )

    source_pixels = {tuple(pixel) for pixel in frame.pixels.reshape(-1, 4)}
    output_pixels = {tuple(pixel) for pixel in resized.pixels.reshape(-1, 4)}

    red_index = 0 if pixel_format is PixelFormat.RGBA else 2

    assert output_pixels.issubset(source_pixels)

    # The fully transparent red pixel retains its stored color.
    assert any(
        pixel[3] == value_range.minimum and pixel[red_index] == value_range.maximum
        for pixel in output_pixels
    )


@pytest.mark.parametrize(
    "pixel_format",
    [PixelFormat.RGBA, PixelFormat.BGRA],
)
@pytest.mark.parametrize(
    ("dtype", "value_range"),
    [
        (np.uint8, PixelValueRange(0, 255)),
        (np.uint16, PixelValueRange(0, 65535)),
        (np.float32, PixelValueRange(0.0, 1.0)),
    ],
    ids=["uint8", "uint16", "float32"],
)
@pytest.mark.parametrize(
    "resampling",
    [
        ResamplingMethod.BILINEAR,
        ResamplingMethod.BICUBIC,
        ResamplingMethod.LANCZOS,
    ],
)
def test_resize_image_premultiplied_alpha_prevents_transparent_color_bleeding(
    pixel_format: PixelFormat,
    dtype: type,
    value_range: PixelValueRange,
    resampling: ResamplingMethod,
) -> None:
    """Transparent RGB values do not contaminate visible interpolated pixels."""

    frame = _make_alpha_edge_frame(pixel_format, dtype, value_range)

    resized = resize_image(
        frame,
        width=3,
        height=1,
        resampling=resampling,
    )

    red_index = 0 if pixel_format is PixelFormat.RGBA else 2
    blue_index = 2 if pixel_format is PixelFormat.RGBA else 0

    alpha = resized.pixels[..., 3]
    visible_pixels = alpha > value_range.minimum

    assert visible_pixels.any()

    # The transparent red input must not introduce red into the output.
    np.testing.assert_array_equal(
        resized.pixels[..., red_index],
        np.full(
            resized.pixels.shape[:2],
            value_range.minimum,
            dtype=dtype,
        ),
    )

    # Visible output remains blue.
    np.testing.assert_allclose(
        resized.pixels[..., blue_index][visible_pixels],
        value_range.maximum,
        rtol=1e-5,
        atol=1e-5,
    )

    assert np.isfinite(resized.pixels).all()
    assert alpha.min() >= value_range.minimum
    assert alpha.max() <= value_range.maximum


@pytest.mark.parametrize(
    "pixel_format",
    [PixelFormat.RGBA, PixelFormat.BGRA],
)
@pytest.mark.parametrize(
    ("dtype", "value_range"),
    [
        (np.uint8, PixelValueRange(0, 255)),
        (np.uint16, PixelValueRange(0, 65535)),
        (np.float32, PixelValueRange(0.0, 1.0)),
    ],
    ids=["uint8", "uint16", "float32"],
)
@pytest.mark.parametrize(
    "resampling",
    [
        ResamplingMethod.BILINEAR,
        ResamplingMethod.BICUBIC,
        ResamplingMethod.LANCZOS,
    ],
)
def test_resize_image_fully_transparent_output_uses_minimum_color_values(
    pixel_format: PixelFormat,
    dtype: type,
    value_range: PixelValueRange,
    resampling: ResamplingMethod,
) -> None:
    """Zero-alpha output uses the declared minimum for every color channel."""

    pixels = np.full(
        (2, 3, 4),
        value_range.maximum,
        dtype=dtype,
    )

    pixels[..., 3] = value_range.minimum

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    resized = resize_image(
        frame,
        width=5,
        height=4,
        resampling=resampling,
    )

    assert np.all(resized.pixels[..., 3] == value_range.minimum)

    assert np.all(resized.pixels[..., :3] == value_range.minimum)

    assert np.isfinite(resized.pixels).all()


@pytest.mark.parametrize("pixel_format", list(PixelFormat))
@pytest.mark.parametrize(
    ("dtype", "value_range"),
    [
        (np.uint8, PixelValueRange(0, 255)),
        (np.uint16, PixelValueRange(0, 65535)),
        (np.float32, PixelValueRange(0.0, 1.0)),
    ],
    ids=["uint8", "uint16", "float32"],
)
@pytest.mark.parametrize("resampling", list(ResamplingMethod))
def test_resize_image_returns_independently_owned_immutable_storage(
    pixel_format: PixelFormat,
    dtype: type,
    value_range: PixelValueRange,
    resampling: ResamplingMethod,
) -> None:
    """Every resize creates independent storage with immutable backing."""

    channel_counts = {
        PixelFormat.GRAYSCALE: 1,
        PixelFormat.RGB: 3,
        PixelFormat.BGR: 3,
        PixelFormat.RGBA: 4,
        PixelFormat.BGRA: 4,
    }

    channels = channel_counts[pixel_format]

    shape = (4, 5) if pixel_format is PixelFormat.GRAYSCALE else (4, 5, channels)

    pixel_count = int(np.prod(shape))

    if dtype is np.float32:
        pixels = np.linspace(
            0.0,
            1.0,
            num=pixel_count,
            dtype=np.float32,
        ).reshape(shape)

    else:
        pixels = np.arange(pixel_count, dtype=np.uint32).reshape(shape).astype(dtype)

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    original_pixels = frame.pixels.copy()

    resized = resize_image(
        frame,
        width=7,
        height=3,
        resampling=resampling,
    )

    # The original image must remain unchanged.
    np.testing.assert_array_equal(frame.pixels, original_pixels)

    # The result must be a distinct image with independent memory.
    assert resized is not frame
    assert not np.shares_memory(resized.pixels, frame.pixels)

    # The exposed result must be read-only.
    assert not resized.pixels.flags.writeable

    with pytest.raises(ValueError):
        resized.pixels.setflags(write=True)

    # Metadata must remain constant
    assert resized.pixel_format is pixel_format
    assert resized.value_range == value_range
    assert resized.pixels.dtype == np.dtype(dtype)


def test_resize_image_respects_fractional_integer_value_range_boundaries() -> None:
    """Integer output remains within the integer interval of its declared range."""

    frame = ImageFrame(
        pixels=np.array(
            [
                [1, 10],
                [2, 9],
            ],
            dtype=np.uint8,
        ),
        pixel_format=PixelFormat.GRAYSCALE,
        value_range=PixelValueRange(0.2, 10.8),
    )

    resized = resize_image(
        frame, width=11, height=9, resampling=ResamplingMethod.LANCZOS
    )

    assert resized.pixels.min() >= 1
    assert resized.pixels.max() <= 10
    assert resized.value_range == PixelValueRange(0.2, 10.8)
    assert resized.pixels.dtype == np.uint8


@pytest.mark.parametrize(
    "pixel_format",
    [PixelFormat.RGBA, PixelFormat.BGRA],
)
def test_resize_image_normalizes_alpha_using_declared_value_range(
    pixel_format: PixelFormat,
) -> None:
    """Alpha normalization accounts for a nonzero declared minimum."""

    value_range = PixelValueRange(10, 210)

    red_index = 0 if pixel_format is PixelFormat.RGBA else 2
    blue_index = 2 if pixel_format is PixelFormat.RGBA else 0

    pixels = np.full((1, 2, 4), 10, dtype=np.uint8)

    # Transparent red.
    pixels[0, 0, red_index] = 210

    # Opaque blue.
    pixels[0, 1, blue_index] = 210
    pixels[0, 1, 3] = 210

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )

    resized = resize_image(
        frame,
        width=3,
        height=1,
        resampling=ResamplingMethod.BILINEAR,
    )

    alpha = resized.pixels[..., 3]
    visible_pixels = alpha > value_range.minimum

    assert visible_pixels.any()

    np.testing.assert_array_equal(
        resized.pixels[..., red_index], np.full((1, 3), 10, dtype=np.uint8)
    )

    np.testing.assert_allclose(
        resized.pixels[..., blue_index][visible_pixels],
        210,
        atol=1,
    )

    assert alpha.min() >= 10
    assert alpha.max() <= 210


@pytest.mark.parametrize(
    ("pixel_format", "channel_values"),
    [
        (PixelFormat.RGB, (17, 53, 101)),
        (PixelFormat.BGR, (17, 53, 101)),
        (PixelFormat.RGBA, (17, 53, 101, 255)),
        (PixelFormat.BGRA, (17, 53, 101, 255)),
    ],
)
def test_resize_image_preserves_channel_order(
    pixel_format: PixelFormat,
    channel_values: tuple[int, ...],
) -> None:
    """Resizing does not reorder color or alpha channels."""

    values = np.array(channel_values, dtype=np.uint8)

    pixels = np.broadcast_to(values, (2, 3, len(channel_values))).copy()

    frame = ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=PixelValueRange(0, 255),
    )

    resized = resize_image(
        frame,
        width=7,
        height=5,
        resampling=ResamplingMethod.BICUBIC,
    )

    for channel_index, expected_value in enumerate(channel_values):
        np.testing.assert_array_equal(
            resized.pixels[..., channel_index],
            expected_value,
        )

    assert resized.pixel_format is pixel_format
