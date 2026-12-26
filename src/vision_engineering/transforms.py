"""Deterministic spatial transformations for computer vision images."""

from __future__ import annotations

import numpy as np

from vision_engineering.image import ImageFrame


def crop_image(
    frame: object,
    x: object,
    y: object,
    width: object,
    height: object,
) -> ImageFrame:
    """Extract a rectangular region from an image.

    Coordinates use a top-left origin and half-open boundaries.

    Args:
        frame: Validated source image.
        x: Horizontal starting coordinate.
        y: Vertical starting coordinate.
        width: Requested crop width.
        height: Requested crop height.

    Returns:
        A new independently owned ImageFrame.
    """

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame instance.")

    coordinates = {
        "x": x,
        "y": y,
        "width": width,
        "height": height,
    }

    for name, value in coordinates.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise TypeError(f"{name} must be an integer.")

    x_value = int(x)
    y_value = int(y)
    width_value = int(width)
    height_value = int(height)

    if x_value < 0 or y_value < 0:
        raise ValueError("Crop coordinates must be non-negative.")

    if width_value <= 0 or height_value <= 0:
        raise ValueError("Crop width and height must be positive.")

    if x_value + width_value > frame.width or y_value + height_value > frame.height:
        raise ValueError("Crop region extends outside the source image.")

    cropped_pixels = frame.pixels[
        y_value : y_value + height_value,
        x_value : x_value + width_value,
    ]

    return ImageFrame(
        pixels=cropped_pixels,
        pixel_format=frame.pixel_format,
        value_range=frame.value_range,
    )


def flip_horizontal(frame: object) -> ImageFrame:
    """Reverse the horizontal pixel order."""

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame instance.")

    flipped_pixels = np.flip(frame.pixels, axis=1)

    return ImageFrame(
        pixels=flipped_pixels,
        pixel_format=frame.pixel_format,
        value_range=frame.value_range,
    )


def flip_vertical(frame: object) -> ImageFrame:
    """Reverse the vertical pixel order."""

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame instance.")

    flipped_pixels = np.flip(frame.pixels, axis=0)

    return ImageFrame(
        pixels=flipped_pixels,
        pixel_format=frame.pixel_format,
        value_range=frame.value_range,
    )


def _rotate_frame(
    frame: object,
    *,
    quarter_turns_counterclockwise: int,
) -> ImageFrame:
    """Return an independently owned image rotated by right angles."""

    if not isinstance(frame, ImageFrame):
        raise TypeError("frame must be an ImageFrame instance.")

    rotated_pixels = np.rot90(
        frame.pixels,
        k=quarter_turns_counterclockwise,
        axes=(0, 1),
    )

    return ImageFrame(
        pixels=rotated_pixels,
        pixel_format=frame.pixel_format,
        value_range=frame.value_range,
    )


def rotate_90_clockwise(frame: object) -> ImageFrame:
    """Rotate an image 90 degrees clockwise."""

    return _rotate_frame(
        frame,
        quarter_turns_counterclockwise=3,
    )


def rotate_180(frame: object) -> ImageFrame:
    """Rotate an image 180 degrees."""

    return _rotate_frame(
        frame,
        quarter_turns_counterclockwise=2,
    )


def rotate_90_counterclockwise(frame: object) -> ImageFrame:
    """Rotate an image 90 degrees counterclockwise."""

    return _rotate_frame(
        frame,
        quarter_turns_counterclockwise=1,
    )
