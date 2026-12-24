# ADR 0001: Image Representation Contract

## Status

Accepted

## Date

2026-12-23

## Context

Computer vision systems process images from multiple sources,
including image files, cameras, video streams, and generated data.

Different libraries and models use different image conventions.

For example:

- OpenCV commonly uses BGR channel ordering.
- Many deep learning workflows use RGB channel ordering.
- NumPy image arrays commonly use HWC layout.
- Deep learning frameworks commonly use CHW or NCHW layouts.

Without an explicit representation contract, implicit conversions
can introduce incorrect color interpretation, tensor shape errors,
and inconsistent preprocessing behavior.

## Decision

The platform will establish an explicit image representation contract.

Initial conventions:

1. Color images use HWC layout.
2. Grayscale images use HW layout.
3. RGB is the canonical color ordering.
4. External BGR inputs must be converted explicitly.
5. Image dimensions must be positive.
6. Integer pixel ranges must correspond to their data types.
7. Floating-point normalization must be explicit.
8. Conversion between image layouts must never happen implicitly.
9. Alpha-channel handling must be explicit.
10. Model tensor conversion will be handled separately from image storage.

## Initial Pixel Representation

| Data type | Storage representation  | Value-range policy                                             |
| --------- | ----------------------- | -------------------------------------------------------------- |
| uint8     | 8-bit unsigned integer  | Values must be within 0–255                                    |
| uint16    | 16-bit unsigned integer | Values must be within the declared sensor or application range |
| float32   | 32-bit floating point   | Values must follow an explicitly declared numerical range      |

### Value-Range Requirements

1. Storage dtype and numerical value range are separate properties.
2. Floating-point images must declare their expected value range.
3. Integer images must not be assumed to use their full representable range.
4. The platform must not silently clip, normalize, rescale, or reinterpret pixel values.
5. Any conversion that changes numerical values must be explicit and documented.

## Consequences

### Positive

- Predictable image interpretation.
- Consistent interoperability between libraries.
- Explicit preprocessing behavior.
- Reduced risk of channel-ordering errors.
- Clear separation between image storage and model tensors.

### Trade-offs

- Some external inputs require explicit conversion.
- Additional validation is necessary.
- Different image modalities may eventually require specialized contracts.

## Future Considerations

- High dynamic range images.
- Medical and scientific imaging.
- Multispectral and hyperspectral imagery.
- Image metadata and physical units.
- GPU-resident image representations.
- Zero-copy memory interoperability.
