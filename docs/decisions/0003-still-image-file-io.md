# ADR 0003: Still-Image File I/O Backend and Contract

## Status

Accepted

## Date

2026-12-24

## Context

The platform currently represents images using the validated
ImageFrame abstraction backed by NumPy arrays.

The platform needs a reliable mechanism for loading image files
into ImageFrame instances and writing ImageFrame instances
back to disk.

File interoperability must preserve the existing pixel format,
data type, numerical values, and alpha-channel guarantees.

The image representation layer must remain independent of
specific image-file libraries.

## Decision

### 1. Initial File I/O Backend

Pillow will be the initial still-image file I/O backend.

Pillow will be responsible for image decoding and encoding.

The core ImageFrame implementation will not import Pillow.

OpenCV will be evaluated separately for future computer vision,
camera acquisition, and video-processing requirements.

### 2. Initial File Format Scope

The first implementation will support single-frame PNG images.

PNG is selected because it provides lossless image compression
and allows exact pixel-value round-trip testing.

JPEG, TIFF, WebP, animated images, and multipage images are
outside the initial implementation scope.

### 3. Image Decoding

The public decoding interface will be:

    read_image(
        path,
        value_range=PixelValueRange(...)
    ) -> ImageFrame

The decoder must:

- Accept filesystem paths.
- Identify and decode PNG files.
- Load image data before releasing the underlying file.
- Use proper file-resource management.
- Preserve supported pixel values without implicit normalization.
- Determine PixelFormat from the supported image mode.
- Require an explicit PixelValueRange.
- Reject unsupported image modes.
- Reject multiframe images until explicit frame selection exists.

Initial supported representations:

- 8-bit grayscale
- 8-bit RGB
- 8-bit RGBA
- 16-bit unsigned grayscale, provided the decoder exposes
  the values without an unintended dtype conversion.

Palette, CMYK, unsupported floating-point, and other
unimplemented modes must be rejected rather than silently
converted or reinterpreted.

### 4. Numerical Value-Range Handling

Image files do not necessarily contain the application's
intended numerical pixel value range.

Consequently:

- PixelValueRange must be explicitly supplied when reading.
- The decoder must not infer or normalize the value range.
- PNG encoding does not persist PixelValueRange.
- Callers must provide the appropriate value range when
  reading an encoded image again.

### 5. Image Encoding

The public encoding interface will be:

    write_image(frame, path) -> None

The initial encoder will support PNG output.

The encoder must:

- Preserve supported pixel values.
- Preserve image dimensions.
- Preserve supported data types.
- Preserve alpha when present.
- Explicitly reorder BGR to RGB and BGRA to RGBA when required.
- Never silently remove alpha.
- Reject unsupported dtype and pixel-format combinations.
- Never silently normalize or clip image values.

Only combinations verified against Pillow's actual encoding
capabilities will be supported.

### 6. File Metadata

The initial ImageFrame representation does not contain
a general image metadata model.

The initial adapter will not guarantee preservation of:

- EXIF metadata
- ICC color profiles
- Other format-specific metadata

No automatic color-profile conversion or EXIF orientation
transformation will be performed.

### 7. Error Handling

The image I/O layer must distinguish:

- Missing or inaccessible files.
- Invalid or corrupted image files.
- Unsupported image modes.
- Unsupported image encoding combinations.

Filesystem exceptions should remain distinguishable from
image-decoding and image-encoding failures.

### 8. Resource Management

Pillow file resources must be managed explicitly.

Image decoding must complete while the associated file
resource is valid.

The implementation must not globally disable Pillow's
image-size and decompression-bomb safeguards.

## Consequences

### Positive

- Separation between image representation and file I/O.
- Lossless PNG round-trip validation.
- Explicit pixel-format handling.
- Preserved numerical integrity.
- Controlled alpha-channel behavior.
- A foundation for future image-file adapters.

### Trade-offs

- Initial format coverage is deliberately limited.
- Unsupported Pillow modes require explicit future policies.
- PixelValueRange must be supplied again after decoding.
- File metadata preservation is not yet implemented.

## Future Considerations

- JPEG decoding and explicitly lossy encoding.
- TIFF and high-bit-depth image support.
- Palette image expansion.
- ICC profiles and color management.
- EXIF orientation handling.
- Animated and multipage image decoding.
- OpenCV interoperability.
- Asynchronous and streaming image I/O.
