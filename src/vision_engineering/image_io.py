"""Still-image file decoding and encoding interoperability."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
from PIL import Image, UnidentifiedImageError

from vision_engineering.image import ImageFrame, PixelFormat, PixelValueRange


class ImageIOError(Exception):
    """Base exception for image file interoperability errors."""


class ImageDecodeError(ImageIOError):
    """Raised when an image file cannot be decoded."""


class ImageEncodeError(ImageIOError):
    """Raised when an image cannot be encoded."""


class UnsupportedImageEncodingError(ImageEncodeError):
    """Raised when a pixel format and dtype combination cannot be encoded."""


class UnsupportedImageFormatError(ImageIOError):
    """Raised when an image format is not supported."""


class UnsupportedImageModeError(ImageIOError):
    """Raised when an image uses an unsupported pixel representation."""


class UnsupportedImageFrameCountError(ImageIOError):
    """Raised when an image contains an unsupported number of frames."""


_SUPPORTED_PNG_MODES: Final = {
    "L": (PixelFormat.GRAYSCALE, np.dtype(np.uint8)),
    "RGB": (PixelFormat.RGB, np.dtype(np.uint8)),
    "RGBA": (PixelFormat.RGBA, np.dtype(np.uint8)),
    "I;16": (PixelFormat.GRAYSCALE, np.dtype(np.uint16)),
}


def read_image(
    path: str | Path,
    *,
    value_range: object,
) -> ImageFrame:
    """Decode a supported PNG image into a validated ImageFrame.

    Supported representations:
    - L: uint8 grayscale
    - RGB: uint8 RGB
    - RGBA: uint8 RGBA
    - I;16: uint16 grayscale

    The caller must explicitly declare the numerical pixel value range.
    """

    if not isinstance(value_range, PixelValueRange):
        raise TypeError("value_range must be a PixelValueRange instance")

    source_path = Path(path)

    # Open the filesystem resource separately so filesystem errors
    # such as FileNotFoundError remain distinguishable.
    with source_path.open("rb") as source:
        try:
            with Image.open(source) as decoded:
                if decoded.format != "PNG":
                    raise UnsupportedImageFormatError(
                        f"Unsupported image format: {decoded.format}. "
                        "Only PNG is supported."
                    )

                frame_count = getattr(decoded, "n_frames", 1)

                if frame_count != 1:
                    raise UnsupportedImageFrameCountError(
                        "Multiframe images are not supported. "
                        f"Detected {frame_count} frames."
                    )

                mode = decoded.mode
                mode_specification = _SUPPORTED_PNG_MODES.get(mode)

                if mode_specification is None:
                    raise UnsupportedImageModeError(f"Unsupported PNG mode: {mode!r}.")

                pixel_format, expected_dtype = mode_specification

                # Pillow decoding is lazy. Load before closing the file.
                decoded.load()

                # Create independent NumPy storage before the Pillow
                # image and its underlying file are closed.
                pixels = np.array(decoded, copy=True)

        except UnidentifiedImageError as exc:
            raise ImageDecodeError(
                f"Could not identify image file: {source_path}."
            ) from exc

        except OSError as exc:
            # Preserve operating-system errors, while translating
            # Pillow decoding errors into our image I/O exception.
            if exc.errno is not None:
                raise

            raise ImageDecodeError(
                f"Could not decode image file: {source_path}."
            ) from exc

    if pixels.dtype != expected_dtype:
        raise ImageDecodeError(
            f"Unexpected decoded dtype for Pillow mode {mode!r}: "
            f"expected {expected_dtype}, received {pixels.dtype}."
        )

    return ImageFrame(
        pixels=pixels,
        pixel_format=pixel_format,
        value_range=value_range,
    )


def write_image(
    frame: object,
    path: str | Path,
) -> None:
    """Encode a validated ImageFrame as a PNG image.

    Supported representations:
    - GRAYSCALE: uint8 and uint16
    - RGB: uint8
    - BGR: uint8, explicitly reordered to RGB
    - RGBA: uint8
    - BGRA: uint8, explicitly reordered to RGBA

    Floating-point images and unsupported pixel format/dtype
    combinations are rejected without implicit conversion.
    """

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame instance.")

    output_path = Path(path)

    if output_path.suffix.lower() != ".png":
        raise UnsupportedImageFormatError("Only PNG output paths are supported.")

    pixel_format = frame.pixel_format
    dtype = frame.pixels.dtype

    if pixel_format is PixelFormat.GRAYSCALE:
        if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16)):
            raise UnsupportedImageEncodingError(
                f"Unsupported PNG encoding combination: "
                f"{pixel_format.value} with {dtype}."
            )

        encoding_frame = frame

    elif dtype == np.dtype(np.uint8):
        if pixel_format is PixelFormat.BGR:
            encoding_frame = frame.reorder_channels(PixelFormat.RGB)

        elif pixel_format is PixelFormat.BGRA:
            encoding_frame = frame.reorder_channels(PixelFormat.RGBA)

        elif pixel_format in (PixelFormat.RGB, PixelFormat.RGBA):
            encoding_frame = frame

        else:
            raise UnsupportedImageEncodingError(
                f"Unsupported PNG pixel format: {pixel_format.value}."
            )

    else:
        raise UnsupportedImageEncodingError(
            f"Unsupported PNG encoding combination: "
            f"{pixel_format.value} with {dtype}."
        )

    try:
        encoded_image = Image.fromarray(encoding_frame.pixels)
    except (TypeError, ValueError, OSError) as exc:
        raise ImageEncodeError(
            f"Could not prepare image for PNG encoding: {output_path}."
        ) from exc

    try:
        with output_path.open("wb") as destination:
            encoded_image.save(destination, format="PNG")
    except OSError as exc:
        if exc.errno is not None:
            raise

        raise ImageEncodeError(
            f"Could not encode image as PNG: {output_path}."
        ) from exc

    finally:
        encoded_image.close()
