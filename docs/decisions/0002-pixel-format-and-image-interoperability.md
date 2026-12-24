# ADR 0002: Pixel Format and Image Interoperability

## Status

Accepted

## Date

2026-12-24

## Context

The initial ImageFrame implementation uses an enum named ColorSpace to represent grayscale, RGB, and RGBA pixel formats.

However, RGB, BGR, RGBA, and BGRA describe pixel component organization and channel ordering rather than necessarily describing different color spaces or color encodings.

For example, RGB and BGR images may contain identical pixel information with a different channel ordering.

Treating channel ordering as color-space metadata can lead to incorrect assumptions when integrating OpenCV, image libraries, and machine-learning frameworks.

## Decision

### 1. Pixel Format

The existing ColorSpace enum will be replaced with PixelFormat.

The initial supported formats are:

- GRAYSCALE
- RGB
- BGR
- RGBA
- BGRA

PixelFormat describes pixel components and channel ordering. It does not declare the image's memory layout, color encoding, or transfer function.

ImageFrame will expose this metadata through a pixel_format constructor argument and property, replacing color_space.

### 2. Image Memory Layout

- Grayscale images use HW layout.
- Three-channel images use HWC layout.
- Four-channel images use HWC layout.
- Existing dtype and numerical range constraints remain unchanged.

### 3. Preferred Processing Representation

RGB is the preferred processing representation for three-channel color images.

RGBA is the preferred processing representation when alpha is present.

ImageFrame will preserve the explicitly declared input pixel format. Construction will not automatically convert BGR or BGRA inputs.

Conversion to a preferred processing representation must be explicitly requested.

### 4. Explicit Channel Reordering

The platform will support these operations:

- RGB to BGR
- BGR to RGB
- RGBA to BGRA
- BGRA to RGBA

Channel reordering must:

- Be explicitly requested.
- Preserve image dimensions.
- Preserve dtype.
- Preserve all numerical pixel values.
- Preserve the declared pixel value range.
- Preserve alpha values and their position as the final channel.
- Return an independently owned ImageFrame.

Unsupported transformations must raise an appropriate exception.

### 5. Alpha Handling

Channel reordering must never create, remove, or modify alpha data.

Adding or removing an alpha channel requires a separate explicit operation and is outside this decision's scope.

### 6. Color Encoding

Pixel format and color encoding are independent properties.

This decision does not introduce automatic conversion between sRGB, linear RGB, or other color encodings.

Color encoding and color-profile management will be addressed in a separate architectural decision when required.

### 7. Library Interoperability

The image representation layer will use NumPy for channel reordering.

An OpenCV installation is not required for the initial implementation.

OpenCV-specific decoding, encoding, and adapter functionality will be introduced separately when justified by project requirements.

## Consequences

### Positive

- Accurate distinction between pixel format and color encoding.
- Explicit handling of OpenCV-style BGR and BGRA arrays.
- Preservation of alpha information.
- Predictable interoperability with downstream libraries.
- Reduced risk of silent channel-ordering errors.

### Trade-offs

- External callers must declare pixel formats.
- Explicit conversions are required when channel ordering differs.
- Additional metadata and validation tests are necessary.

## Future Considerations

- sRGB and linear RGB encoding metadata.
- ICC color profiles.
- Premultiplied versus straight alpha.
- OpenCV image decoding and encoding adapters.
- Pillow interoperability.
- PyTorch tensor conversion.
- Zero-copy interoperability where safe and practical.
