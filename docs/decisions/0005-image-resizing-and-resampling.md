# ADR 0005 — Image Resizing and Resampling

- **Status:** Accepted
- **Date:** 2026-12-26
- **Decision scope:** Image resizing, interpolation, numerical behavior, and backend integration

## 1. Context

The image-processing foundation currently supports:

- A validated, immutable `ImageFrame` representation.
- Five explicit pixel formats: `GRAYSCALE`, `RGB`, `BGR`, `RGBA`, and `BGRA`.
- Three supported storage dtypes: `uint8`, `uint16`, and `float32`.
- Explicit `PixelValueRange` declarations.
- PNG decoding and encoding.
- Deterministic cropping, horizontal and vertical flipping, and right-angle rotations.

Spatial transformations implemented so far rearrange existing pixel values without introducing new values.

Image resizing is different. Interpolation calculates output values using one or more source pixels. Depending on the selected resampling method, output values can differ from every input value and may exceed the source's declared numerical range.

The implementation must therefore establish explicit policies for:

- Output dimensions and aspect ratio.
- Resampling algorithm selection.
- Pixel-center coordinate mapping.
- Integer quantization and floating-point behavior.
- Interpolation overshoot and clipping.
- Alpha-channel processing.
- Pixel-format and dtype interoperability.
- Output ownership and immutability.
- Backend limitations and failure behavior.

### 1.1 Pillow compatibility experiment

The development environment was tested with Pillow 13.0.0.

| NumPy input representation | Pillow mode                        | NEAREST | BILINEAR | BICUBIC | LANCZOS |
| -------------------------- | ---------------------------------- | ------- | -------- | ------- | ------- |
| Grayscale uint8            | L                                  | Pass    | Pass     | Pass    | Pass    |
| RGB uint8                  | RGB                                | Pass    | Pass     | Pass    | Pass    |
| RGBA uint8                 | RGBA                               | Pass    | Pass     | Pass    | Pass    |
| Grayscale uint16           | I;16                               | Pass    | Pass     | Pass    | Pass    |
| RGB uint16                 | Unsupported by direct construction | Fail    | Fail     | Fail    | Fail    |
| Grayscale float32          | F                                  | Pass    | Pass     | Pass    | Pass    |
| RGB float32                | Unsupported by direct construction | Fail    | Fail     | Fail    | Fail    |

The compatibility experiment established that Pillow can resize all tested grayscale representations and 8-bit multichannel representations.

It also established that direct construction of multichannel `uint16` and `float32` arrays through `Image.fromarray()` is unsupported.

The implementation will avoid this limitation through single-channel floating-point processing.

The experiment used zero-filled images. It did not establish numerical interpolation accuracy, alpha behavior, overshoot characteristics, or integer rounding behavior. Those properties must be verified through unit tests.

## 2. Goals

The implementation must:

1. Provide a deterministic, explicitly selected resizing operation.
2. Support every existing `PixelFormat` and supported dtype.
3. Preserve the source pixel format, dtype, and declared value range.
4. Make interpolation and numerical conversion behavior explicit.
5. Prevent invalid output values from violating `ImageFrame` invariants.
6. Correctly handle alpha-bearing images.
7. Return new, independently owned, immutable image storage.
8. Reuse the existing NumPy and Pillow dependencies.
9. Avoid hidden normalization, channel reordering, or color conversion.
10. Provide test coverage for both normal and adversarial inputs.

## 3. Non-goals

This decision does not introduce:

- Automatic aspect-ratio preservation.
- Letterboxing, padding, or cropping.
- Automatic image orientation correction.
- Arbitrary affine or perspective transformations.
- GPU-based or batched image resizing.
- Resizing of video streams.
- Landmark, bounding-box, or camera-calibration metadata objects.
- Automatic conversion between sRGB and linear-light color.
- A general-purpose image augmentation framework.
- A new dependency such as OpenCV or SciPy.

These capabilities may be considered in later architectural decisions.

## 4. Public API

Create:

`src/vision_engineering/resizing.py`

Expose a project-owned resampling enum:

    class ResamplingMethod(StrEnum):
        NEAREST = "nearest"
        BILINEAR = "bilinear"
        BICUBIC = "bicubic"
        LANCZOS = "lanczos"

Expose:

    def resize_image(
        frame: ImageFrame,
        *,
        width: int,
        height: int,
        resampling: ResamplingMethod,
    ) -> ImageFrame:
        ...

The API deliberately uses keyword-only dimensions and method selection.

This prevents ambiguity between width and height and requires callers to make the interpolation policy explicit.

The project-owned enum prevents direct exposure of Pillow-specific enum types in the public API.

The function must reject arbitrary strings and unsupported enum values.

Runtime validation must accept Python integers and NumPy integer scalars while rejecting Python booleans and NumPy booleans.

## 5. Output dimensions and aspect ratio

The caller supplies the exact target dimensions:

- `width`: output width in pixels.
- `height`: output height in pixels.

Both dimensions must be positive integers.

The implementation must reject:

- Zero dimensions.
- Negative dimensions.
- Floating-point dimensions.
- String dimensions.
- Boolean dimensions.
- NumPy boolean dimensions.

There is no implicit aspect-ratio policy.

The output dimensions may change the source aspect ratio. The operation will resize the full source image to the exact requested dimensions.

No automatic cropping, padding, or letterboxing is permitted.

The output shape must be:

- Grayscale: `(height, width)`
- Color: `(height, width, channels)`

For a target size identical to the source size, the function must return an independent copy preserving the exact original pixel values. Interpolation must not introduce unnecessary numerical changes in this identity case.

## 6. Coordinate system and geometric mapping

The image coordinate system retains the convention established by ADR 0004:

- Origin at the top-left.
- X increases from left to right.
- Y increases from top to bottom.
- Pixels are indexed as `pixels[y, x]`.

For an input image of dimensions `(source_width, source_height)` and an output image of dimensions `(width, height)`:

    scale_x = width / source_width
    scale_y = height / source_height

Pixel centers use a half-pixel coordinate convention.

For a source keypoint expressed in pixel-index coordinates:

    x_out = (x_in + 0.5) * scale_x - 0.5
    y_out = (y_in + 0.5) * scale_y - 0.5

Bounding-box coordinates expressed as continuous pixel-edge coordinates are scaled directly:

    x_out = x_in * scale_x
    y_out = y_in * scale_y

This resizing function returns an `ImageFrame`, not an annotation transformation object.

Callers remain responsible for applying the corresponding coordinate transformation to external landmarks, bounding boxes, masks, or other spatial annotations.

## 7. Supported resampling methods

The initial implementation supports four methods.

### 7.1 NEAREST

Selects the nearest source pixel for each output pixel.

Properties:

- Does not blend neighboring pixel values.
- Does not introduce new label values.
- Appropriate for segmentation masks, categorical labels, and discrete-valued images.
- Can produce aliasing when downsampling.
- Does not require premultiplied-alpha processing.

The API cannot infer whether an image contains categorical labels. Selecting nearest-neighbor for such data remains the caller's responsibility.

### 7.2 BILINEAR

Uses linear interpolation across source pixels contributing to each output pixel.

Properties:

- Produces smooth transitions.
- Generally avoids overshoot for ordinary scalar-valued input.
- Can soften edges and fine details.
- Appropriate for many continuous-valued image applications.

### 7.3 BICUBIC

Uses cubic interpolation over the contributing source neighborhood.

Properties:

- Can retain sharper details than bilinear interpolation.
- Can introduce ringing and overshoot.
- Requires numerical clipping to the declared output range.

### 7.4 LANCZOS

Uses a truncated sinc-based resampling filter.

Properties:

- Suitable for high-quality resizing.
- Can preserve more detail than simpler interpolation methods.
- Has a higher computational cost than simpler filters.
- Can introduce ringing and overshoot.
- Requires numerical clipping to the declared output range.

### 7.5 Deferred methods

The following Pillow methods are not included in the initial public enum:

- BOX
- HAMMING
- MKS2013
- MKS2021

Pillow 13.0 provides additional resampling kernels, including MKS2013 and MKS2021.

They are deferred until representative quality and performance experiments justify expanding the public contract.

The initial API must not silently substitute one method for another.

## 8. Backend selection and channel processing

Pillow remains the initial resampling backend.

No additional production dependency is required.

### 8.1 Single-channel floating-point backend

Every source channel will be processed as an independent two-dimensional floating-point plane.

The backend preparation procedure is:

1. Extract a grayscale image or an individual color channel.
2. Convert the plane to `numpy.float32`.
3. Construct a Pillow floating-point image in mode `F`.
4. Resize using the explicitly selected Pillow resampling method.
5. Extract the resulting two-dimensional `float32` array.
6. Reconstruct the original grayscale or multichannel representation.

This approach avoids direct multichannel high-bit-depth Pillow limitations.

It supports:

- Grayscale uint8.
- Grayscale uint16.
- Grayscale float32.
- RGB and BGR uint8.
- RGBA and BGRA uint8.
- RGB and BGR uint16.
- RGBA and BGRA uint16.
- RGB and BGR float32.
- RGBA and BGRA float32.

The conversion of uint8 and uint16 values to float32 is exact because every integer in those ranges is representable in float32.

Float32 inputs remain float32.

The implementation must explicitly supply the Pillow resampling filter rather than relying on Pillow's default.

### 8.2 Channel order

For multichannel inputs, each channel is resized independently using the same dimensions and resampling method.

The implementation must preserve channel order exactly.

No conversion between RGB and BGR is allowed.

No color-space conversion is allowed.

For RGBA and BGRA images, the last channel is always the alpha channel.

### 8.3 Backend configuration

The initial implementation must explicitly use:

    reducing_gap=None

This disables Pillow's optional preliminary reduction optimization and establishes a straightforward reference resampling path.

Performance optimizations may be introduced after benchmarking, provided they do not silently alter the public contract.

The backend must receive target dimensions in Pillow's `(width, height)` order.

## 9. Alpha-channel handling

Alpha-bearing formats are:

- RGBA
- BGRA

The alpha channel must be handled explicitly for all supported dtypes.

### 9.1 Nearest-neighbor

Nearest-neighbor resizing operates on all four channels independently.

This preserves the selected source pixel exactly, including any RGB values stored in fully transparent pixels.

Premultiplication is not required because no neighboring pixels are blended.

### 9.2 Non-nearest interpolation

For bilinear, bicubic, and Lanczos interpolation, color channels must be premultiplied by normalized alpha before resampling.

The alpha normalization uses the declared `PixelValueRange`:

    alpha_normalized = (
        alpha - value_range.minimum
    ) / (
        value_range.maximum - value_range.minimum
    )

The resulting normalized alpha is in the interval `[0, 1]` for valid source values.

Each color channel is premultiplied:

    premultiplied_color = color * alpha_normalized

The premultiplied color channels and normalized alpha channel are resized independently with the same resampling method.

After resizing:

1. Clip the resized normalized alpha to `[0, 1]`.
2. Unpremultiply each color channel using the clipped resized alpha.
3. Where resized alpha equals zero, set the corresponding color channel to `value_range.minimum`.
4. Convert the normalized alpha back into the declared value range.
5. Apply the output clipping and dtype conversion rules.

Unpremultiplication is defined as:

    if alpha_resized > 0:
        color_resized = premultiplied_color_resized / alpha_resized
    else:
        color_resized = value_range.minimum

A zero-alpha output pixel must not produce division-by-zero, NaN, or infinite values.

This policy prevents invisible RGB values in fully transparent source pixels from bleeding into visible output pixels during non-nearest interpolation.

Premultiplication is performed in the stored numerical component domain.

The implementation does not linearize gamma-encoded color values. Colorimetrically correct linear-light resizing requires a future color-encoding-aware operation.

## 10. Numerical range and output dtype

The output must preserve the source:

- NumPy dtype.
- `PixelFormat`.
- `PixelValueRange`.

The declared value range must not be expanded automatically.

Interpolation can produce values outside the original range, particularly with bicubic and Lanczos filters.

The implementation must therefore apply the following conversion policy.

### 10.1 Integer inputs

Supported integer dtypes:

- uint8
- uint16

After resampling:

1. Verify the intermediate values are finite.
2. Round using NumPy round-to-nearest, ties-to-even semantics.
3. Determine the valid integer interval from the intersection of:
   - The dtype's representable range.
   - The integer values permitted by `PixelValueRange`.
4. Clip the rounded values to this valid integer interval.
5. Convert to the original dtype.

For a declared floating-point boundary, the permitted integer interval is:

    lower_bound = ceil(value_range.minimum)
    upper_bound = floor(value_range.maximum)

This ensures that integer quantization cannot produce output values outside the declared range.

No implicit normalization or scaling is permitted.

### 10.2 Float32 inputs

Float32 interpolation results must remain float32.

Before clipping:

- All output values must be finite.
- NaN and infinite values must not be silently converted into valid-looking pixel values.

After the finite-value check, clip output values to:

    [value_range.minimum, value_range.maximum]

No integer rounding or dtype conversion is applied.

### 10.3 Clipping policy

Clipping is part of the resizing contract.

It is necessary because the resulting `ImageFrame` must continue to satisfy its declared numerical range.

The function must not silently widen `PixelValueRange` to accommodate interpolation overshoot.

## 11. Ownership and immutability

Every successful call must return a new independently owned `ImageFrame`.

Requirements:

- The source frame must remain unchanged.
- The output must not share memory with the source.
- The output must retain immutable backing storage.
- The output must preserve the original `PixelFormat`.
- The output must preserve the original dtype.
- The output must preserve the original `PixelValueRange`.

The identity-size case must also return independent storage.

The implementation must use the existing `ImageFrame` constructor to establish the same ownership and immutability guarantees as the other image operations.

## 12. Validation and errors

The function must validate its inputs before invoking the backend.

### Frame

The input must be an `ImageFrame` instance.

Invalid frame types raise `TypeError`.

### Dimensions

Width and height must be Python or NumPy integer values.

Boolean values are not valid dimensions.

Non-integer types raise `TypeError`.

Zero or negative dimensions raise `ValueError`.

### Resampling method

The method must be a supported `ResamplingMethod` enum member.

Invalid types raise `TypeError`.

Unsupported values raise `ValueError` where applicable.

### Allocation and backend failures

The implementation must not silently substitute a different resampling method or reduce the requested dimensions.

It must not suppress memory-allocation failures.

Backend errors must not result in partially initialized or invalid `ImageFrame` instances.

## 13. Testing requirements

Create:

`tests/unit/test_resizing.py`

The test suite must verify the following categories.

### 13.1 Supported representation matrix

Parameterize across:

- All five `PixelFormat` values.
- All three supported dtypes.
- All four supported resampling methods.

Verify correct output shape, dtype, pixel format, and value range.

This produces a minimum of 60 representation-and-method combinations.

### 13.2 Dimensions

Test:

- Upscaling.
- Downscaling.
- Non-uniform resizing.
- Identity-size resizing.
- Width and height validation.
- Output dimension ordering.
- Grayscale and multichannel shapes.

### 13.3 Interpolation behavior

Use deterministic fixtures with meaningful nonzero data.

Test:

- Nearest-neighbor preservation of source values.
- Categorical-label preservation.
- Bilinear interpolation behavior.
- Bicubic interpolation behavior.
- Lanczos interpolation behavior.
- Known reference patterns.
- Upsampling and downsampling.
- Interpolation overshoot and clipping.

Do not rely exclusively on zero-filled images.

### 13.4 Numerical behavior

Test:

- uint8 output preservation.
- uint16 output preservation.
- float32 output preservation.
- Round-to-nearest, ties-to-even behavior.
- Declared range clipping.
- Float32 finiteness.
- No implicit normalization.
- No dtype promotion in the returned frame.
- Fractional `PixelValueRange` boundaries for integer input.

### 13.5 Alpha behavior

For RGBA and BGRA across all three dtypes, verify:

- Nearest-neighbor preserves selected source pixels.
- Non-nearest resizing uses premultiplied-alpha processing.
- Transparent source colors do not bleed into visible pixels.
- Fully transparent output pixels receive the defined zero-alpha color value.
- Alpha values remain within the declared range.
- No division-by-zero or non-finite values are produced.

### 13.6 Pixel-format behavior

Verify that:

- RGB remains RGB.
- BGR remains BGR.
- RGBA remains RGBA.
- BGRA remains BGRA.
- No channel swaps occur.
- Alpha remains the final channel.

### 13.7 Immutability and ownership

Verify:

- Source pixels are unchanged.
- Output does not share memory with the source.
- Output storage is read-only.
- Output backing storage cannot be made writable through its exposed views.
- Identity-size resizing still creates independent storage.

### 13.8 Invalid inputs

Test:

- Non-ImageFrame input.
- Floating-point dimensions.
- String dimensions.
- Boolean dimensions.
- NumPy boolean dimensions.
- Zero and negative dimensions.
- Invalid resampling types.
- Unsupported resampling values.

## 14. Alternatives considered

### Direct multichannel Pillow resizing

Rejected as the universal backend because the compatibility experiment showed that direct `Image.fromarray()` construction fails for RGB uint16 and RGB float32.

### Channel-wise Pillow mode F resizing

Accepted.

This provides a common numerical backend for all supported dtypes and pixel formats without adding dependencies.

It also allows alpha handling to be implemented explicitly instead of relying on implicit backend-specific behavior.

### OpenCV resizing

Deferred.

OpenCV offers extensive resizing functionality and may provide useful performance benefits.

However, introducing OpenCV now would expand the dependency surface before we have demonstrated a need for it.

It can be evaluated later as an alternative backend with parity and performance tests.

### NumPy-only interpolation implementation

Deferred.

A custom interpolation implementation would increase the amount of numerical code that must be validated and maintained.

Pillow already provides the required initial resampling methods.

A custom backend may be valuable later for specialized numerical, GPU, or batching requirements.

## 15. Consequences

### Positive

- All existing image representations can be resized.
- No new production dependency is required.
- Resampling is explicitly selected by callers.
- Pixel format, dtype, and declared range remain stable.
- Integer quantization is documented and testable.
- Float32 behavior is explicit.
- Alpha handling is independent of Pillow's multichannel limitations.
- The public interface remains separate from the underlying backend.
- Future backend replacement remains possible.

### Trade-offs

- Channel-wise resizing requires multiple Pillow operations for multichannel images.
- Float32 intermediate processing adds memory and computation overhead.
- Integer output is quantized after interpolation.
- Clipping can remove interpolation overshoot.
- Premultiplied-alpha processing adds implementation complexity.
- Resampling operates in the stored component domain rather than automatically using linear-light color.
- Pillow-version changes may alter exact resampled pixel values.

The implementation does not promise bit-for-bit identical output across different Pillow versions or builds.

Deployments requiring exact numerical reproducibility must pin their Pillow and runtime environment.

## 16. Future considerations

The following should be evaluated separately:

- MKS2013 and MKS2021 resampling methods.
- BOX and HAMMING filters.
- Performance benchmarks for multi-channel resizing.
- OpenCV backend parity.
- GPU-based resizing.
- Batched image resizing.
- Aspect-ratio-preserving contain and cover operations.
- Explicit padding policies.
- Linear-light color interpolation.
- Color-encoding metadata.
- Landmark and bounding-box transformation utilities.
- Camera calibration and spatial metadata updates.
- Resampling quality benchmarks using representative image datasets.

## 17. References

1. Pillow 13.0.0 Image API:
   https://pillow.readthedocs.io/en/stable/reference/Image.html

2. Pillow Concepts:
   https://pillow.readthedocs.io/en/stable/handbook/concepts.html

3. Pillow image modes, bands, coordinate conventions, and resampling filters:
   https://pillow.readthedocs.io/en/stable/handbook/concepts.html#filters
