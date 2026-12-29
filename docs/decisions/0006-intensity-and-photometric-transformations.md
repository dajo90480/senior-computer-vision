# ADR 0006 — Intensity and Photometric Transformations

- **Status:** Accepted
- **Date:** 2026-12-26
- **Decision scope:** Pointwise intensity transformations, photometric adjustment, intensity remapping, and grayscale thresholding

## 1. Context

The computer vision foundation currently supports:

- A validated, immutable `ImageFrame` representation.
- Five explicit pixel formats: `GRAYSCALE`, `RGB`, `BGR`, `RGBA`, and `BGRA`.
- Three supported storage dtypes: `uint8`, `uint16`, and `float32`.
- Explicit `PixelValueRange` declarations.
- PNG still-image decoding and encoding.
- Deterministic spatial transformations.
- Image resizing with explicit interpolation and numerical policies.

The existing spatial operations change image geometry or pixel arrangement.

Image resizing additionally creates new pixel values through interpolation.

The next capability is photometric processing: transforming pixel intensities without changing the spatial geometry of the image.

Photometric transformations are important for:

- Brightness and intensity-offset adjustment.
- Contrast enhancement and compression.
- Gamma correction.
- Image inversion.
- Intensity normalization and remapping.
- Binary image generation and threshold-based segmentation.

These operations must preserve the established image representation contract.

In particular, arithmetic must not silently overflow, wrap unsigned integers, promote output dtypes unpredictably, or invalidate the declared numerical range.

The implementation must also distinguish color channels from alpha.

## 2. Goals

The implementation must:

1. Provide deterministic pointwise intensity transformations.
2. Support all existing pixel formats and supported storage dtypes where appropriate.
3. Preserve the source pixel format, dtype, and declared `PixelValueRange`.
4. Define every transformation mathematically.
5. Use explicit intermediate numerical precision.
6. Define integer rounding and clipping behavior.
7. Prevent unsigned integer overflow and wraparound.
8. Preserve alpha values exactly during color photometric operations.
9. Return independently owned, immutable `ImageFrame` instances.
10. Avoid implicit color-space conversion and normalization.
11. Require no additional production dependency.
12. Provide comprehensive tests for normal, boundary, and adversarial inputs.

## 3. Non-goals

This decision does not introduce:

- Histogram equalization.
- Adaptive histogram equalization or CLAHE.
- Adaptive thresholding.
- Otsu threshold selection.
- Automatic threshold estimation.
- Histogram matching.
- Logarithmic or sigmoid intensity transformations.
- Automatic white balance.
- Automatic exposure estimation.
- Color temperature adjustment.
- Saturation, hue, or luminance adjustment.
- RGB-to-grayscale conversion.
- HSV, Lab, or other color-space conversion.
- Linear-light color processing.
- Learned image enhancement.
- Image restoration or denoising.
- GPU-based or batched photometric processing.
- Image augmentation pipelines.

These capabilities may be addressed in later architectural decisions.

## 4. Module and public API

Create:

`src/vision_engineering/photometric.py`

Expose the following public operations.

### 4.1 Brightness adjustment

```python
def adjust_brightness(
    frame: ImageFrame,
    *,
    offset: Real,
) -> ImageFrame:
    ...
```

Adds an explicit numerical offset to each color intensity component.

The offset is expressed in the same numerical units as the image's stored pixel values.

### 4.2 Contrast adjustment

```python
def adjust_contrast(
    frame: ImageFrame,
    *,
    factor: Real,
) -> ImageFrame:
    ...
```

Adjusts contrast around the midpoint of the image's declared `PixelValueRange`.

### 4.3 Gamma adjustment

```python
def adjust_gamma(
    frame: ImageFrame,
    *,
    gamma: Real,
) -> ImageFrame:
    ...
```

Applies a normalized power-law transformation to each color intensity component.

### 4.4 Intensity inversion

```python
def invert_intensity(
    frame: ImageFrame,
) -> ImageFrame:
    ...
```

Produces complementary intensity values relative to the declared `PixelValueRange`.

### 4.5 Intensity rescaling

```python
def rescale_intensity(
    frame: ImageFrame,
    *,
    input_range: PixelValueRange,
) -> ImageFrame:
    ...
```

Linearly maps an explicitly supplied input interval into the image's declared `PixelValueRange`.

Values outside the input interval are saturated to its endpoints before remapping.

### 4.6 Binary thresholding

```python
def threshold_image(
    frame: ImageFrame,
    *,
    threshold: Real,
) -> ImageFrame:
    ...
```

Converts a grayscale image into a binary intensity image using an explicit threshold.

Thresholding is restricted to `GRAYSCALE` in the initial implementation.

### 4.7 Public API conventions

- Operations use project-owned interfaces rather than external library-specific types.
- Parameters controlling mathematical behavior are explicit keyword-only arguments.
- `Real` in the signatures denotes `numbers.Real`.
- Numeric parameters accept Python real numbers and supported NumPy real numeric scalar values.
- Boolean values are not valid numeric parameters, even though Python treats `bool` as a subclass of `int`.
- Unsupported types must raise `TypeError`.
- Invalid numerical parameter values must raise `ValueError`.

The implementation may use typed overload declarations to retain strong static typing while preserving runtime validation of untrusted or dynamically supplied arguments.

## 5. Supported image representations

The five existing pixel formats remain supported:

- `GRAYSCALE`
- `RGB`
- `BGR`
- `RGBA`
- `BGRA`

The supported storage dtypes remain:

- `uint8`
- `uint16`
- `float32`

Grayscale uses a two-dimensional `(height, width)` layout.

Color images use an HWC `(height, width, channels)` layout.

The implementation must not reinterpret RGB as BGR or reorder channels.

Photometric operations apply the same numerical transformation independently to each color component.

No implicit conversion to luminance or another color representation is permitted.

## 6. Color and alpha-channel policy

### 6.1 Color channels

For `GRAYSCALE`, the transformation operates on every pixel.

For `RGB` and `BGR`, it operates independently on all three channels.

For `RGBA` and `BGRA`, it operates independently on the first three color channels.

The transformation must not depend on whether the stored channel ordering is RGB or BGR.

### 6.2 Alpha channel

For `RGBA` and `BGRA`, the fourth channel is alpha.

All photometric operations in this decision must preserve alpha values exactly.

The alpha channel must not be:

- Brightness adjusted.
- Contrast adjusted.
- Gamma corrected.
- Inverted.
- Rescaled.
- Thresholded.

The alpha array must be copied unchanged into the output representation.

This behavior differs from spatial interpolation.

Pointwise photometric transformations do not blend neighboring pixels. Consequently, premultiplied-alpha processing is unnecessary.

No alpha compositing or transparency blending is performed.

### 6.3 Transparent pixels

The color values stored in fully transparent pixels remain subject to the selected color transformation.

Their alpha values remain unchanged.

The implementation must not attempt to infer whether hidden color values in transparent pixels are visually meaningful.

### 6.4 Color encoding

All operations use the stored numerical component values.

No automatic conversion between:

- sRGB and linear RGB.
- RGB and HSV.
- RGB and Lab.
- RGB and grayscale.

For example, gamma adjustment is a numerical power-law operation over stored normalized channel values. It is not a complete color-management pipeline.

Colorimetrically correct linear-light processing requires explicit color-encoding metadata and is deferred.

## 7. Numerical processing contract

All photometric calculations must use explicit `float64` intermediate arrays.

The source array must not be modified in place.

The following procedure applies to every operation:

1. Validate the source `ImageFrame`.
2. Validate operation parameters.
3. Convert source intensity values to `float64`.
4. Apply the mathematical transformation.
5. Restore unchanged alpha values where applicable.
6. Verify that all intermediate output values are finite.
7. Apply the output conversion policy.
8. Construct a new `ImageFrame`.

This avoids relying on implicit NumPy dtype-promotion behavior.

It also prevents unsigned integer arithmetic from wrapping before clipping.

All supported `uint8` and `uint16` values are exactly representable in `float64`.

All finite `float32` values are also exactly representable in `float64`.

The final output must retain the original source dtype.

## 8. Output dtype, rounding, and range policy

Every successful operation must preserve:

- Source NumPy dtype.
- Source `PixelFormat`.
- Source `PixelValueRange`.

### 8.1 Integer outputs

Supported integer output dtypes:

- `uint8`
- `uint16`

The implementation must:

1. Verify that intermediate values are finite.
2. Round using NumPy round-to-nearest, ties-to-even semantics.
3. Determine the valid integer interval from the intersection of the dtype's representable range and the declared `PixelValueRange`.
4. Clip rounded values to this interval.
5. Convert to the original dtype.

For fractional `PixelValueRange` boundaries:

```python
lower_bound = ceil(value_range.minimum)
upper_bound = floor(value_range.maximum)
```

This ensures that integer outputs remain inside the declared numerical interval.

The implementation must not use unsigned arithmetic before converting to the wider intermediate representation.

No implicit normalization, scaling, or dtype widening is allowed.

### 8.2 Float32 outputs

Float32 inputs must produce float32 outputs.

The implementation must:

1. Reject non-finite intermediate values.
2. Determine the representable float32 interval contained within the declared `PixelValueRange`.
3. Select the smallest representable float32 value greater than or equal to the declared minimum.
4. Select the largest representable float32 value less than or equal to the declared maximum.
5. Clip the float64 intermediate values to these representable boundaries.
6. Convert to float32.

The representable boundaries must account for floating-point rounding.

When conversion of the declared minimum produces a float32 value below that minimum, advance to the next representable float32 value toward positive infinity.

When conversion of the declared maximum produces a float32 value above that maximum, move to the next representable float32 value toward negative infinity.

NumPy's `nextafter` operation provides the adjacent representable float32 value needed for this behavior. The operation must use float32 operands or an explicitly specified float32 result dtype so that the adjacent value is computed in the float32 domain.

If the declared range contains no representable float32 value, raise `ValueError`.

This policy ensures that conversion cannot produce float32 pixels outside the declared `PixelValueRange`.

No integer rounding is applied.

### 8.3 Clipping and conversion order

Clipping is part of the public operation contract.

For integer outputs, the order is: finite-value validation, ties-to-even rounding, clipping to the valid integer interval, and conversion to the original integer dtype.

For float32 outputs, the order is: finite-value validation, clipping to the inward float32-representable interval, and conversion to float32.

The implementation must never widen the declared `PixelValueRange` automatically.

### 8.4 Numerical determinism

The mathematical transformation and dtype conversion policy must be deterministic for a fixed input and runtime environment.

The implementation does not promise bit-for-bit identical results across every platform, NumPy build, or future numerical implementation.

## 9. Brightness adjustment

### 9.1 Mathematical definition

For a pixel value `I` and a brightness offset `b`:

```python
O = I + b
```

Where:

- `I` is the source pixel intensity.
- `b` is the caller-supplied offset.
- `O` is the transformed intensity before clipping.

The offset is expressed in the stored intensity domain.

Examples:

- For `uint8`, an offset of `20` adds twenty intensity levels.
- For `uint16`, an offset of `20` also adds twenty intensity levels.
- For a normalized float32 image with range `[0, 1]`, an offset of `0.1` adds one tenth of the declared intensity span.

The offset is not automatically normalized according to dtype.

### 9.2 Parameter validation

The offset must:

- Be a real numeric scalar.
- Not be a boolean.
- Be finite.
- Be representable as a finite float64 value.

Negative offsets are permitted.

Offsets that would produce values outside the declared range cause saturation through the normal output conversion policy.

A non-finite intermediate result must raise `ValueError`.

### 9.3 Identity behavior

An offset of zero must return a new independently owned `ImageFrame` with exactly the same pixel values.

### 9.4 Expected behavior

- Positive offset increases intensity.
- Negative offset decreases intensity.
- Values exceeding the declared maximum saturate.
- Values below the declared minimum saturate.
- Alpha values remain unchanged.

No automatic contrast compensation is performed.

## 10. Contrast adjustment

### 10.1 Mathematical definition

Contrast is adjusted around the midpoint of the declared `PixelValueRange`.

Define:

```python
span = maximum - minimum
midpoint = minimum + span / 2
```

For each pixel:

```python
O = midpoint + factor * (I - midpoint)
```

Where:

- `I` is the source intensity.
- `factor` controls contrast.
- `O` is the transformed value before clipping.

The midpoint is calculated using float64 arithmetic. The implementation must verify that the span and midpoint are finite before using them.

### 10.2 Contrast-factor semantics

The contrast factor must be finite and non-negative.

Interpretation:

| Factor              | Effect                                               |
| ------------------- | ---------------------------------------------------- |
| `0`                 | All color values move to the declared range midpoint |
| Between `0` and `1` | Contrast compression                                 |
| `1`                 | Identity transformation                              |
| Greater than `1`    | Contrast expansion                                   |

Negative contrast factors are rejected.

Inversion remains a separate operation rather than being represented by a negative contrast factor.

### 10.3 Range reference

The midpoint is based on `PixelValueRange`, not the minimum and maximum values observed in the current image.

The operation must not calculate per-image statistics.

This gives the function stable semantics independent of image content.

### 10.4 Clipping

Contrast expansion can produce values outside the declared range.

The normal output conversion policy applies.

### 10.5 Identity behavior

A factor of one must return an independent image preserving exact source pixel values.

### 10.6 Alpha behavior

For RGBA and BGRA, only color components are adjusted.

The alpha channel remains unchanged.

## 11. Gamma adjustment

### 11.1 Mathematical definition

Gamma correction uses normalized intensity values.

Let:

```python
minimum = value_range.minimum
span = value_range.maximum - value_range.minimum
```

Normalize an input pixel:

```python
normalized = (I - minimum) / span
```

Apply the power-law transformation:

```python
corrected = normalized ** gamma
```

Restore the declared numerical range:

```python
O = minimum + corrected * span
```

### 11.2 Gamma convention

The implementation uses the convention:

```python
corrected = normalized ** gamma
```

This convention is consistent with the documented power-law behavior of established image-processing libraries.

Interpretation:

| Gamma               | Effect                                |
| ------------------- | ------------------------------------- |
| `0`                 | Invalid                               |
| Between `0` and `1` | Brightens normalized intensity values |
| `1`                 | Identity transformation               |
| Greater than `1`    | Darkens normalized intensity values   |
| Negative            | Invalid                               |

The gamma parameter must be strictly greater than zero.

This API does not implement the reciprocal exponent convention sometimes used when describing display gamma. The mathematical equation above is authoritative.

### 11.3 Range normalization

Normalization must use the declared `PixelValueRange`.

It must not assume:

- `uint8` means `[0, 255]`.
- `uint16` means `[0, 65535]`.
- float32 means `[0, 1]`.

A frame with a different valid declared range must still be transformed correctly.

### 11.4 Numerical behavior

All normalized calculations use float64 intermediates.

The normalized values must be clipped to `[0, 1]` only as a defensive measure after source validation.

The final result is restored to the original declared numerical range and converted using the standard output policy.

### 11.5 Identity behavior

A gamma value of one must return an independent image with exact source pixel values.

### 11.6 Alpha behavior

Gamma correction applies only to color channels.

The alpha channel remains unchanged.

## 12. Intensity inversion

### 12.1 Mathematical definition

For a source pixel value `I`:

```python
O = minimum + (maximum - I)
```

Where `minimum` and `maximum` are the endpoints of the declared `PixelValueRange`.

This is equivalent to:

```python
O = minimum + maximum - I
```

The implementation should use the first form to avoid unnecessary intermediate addition of range endpoints.

### 12.2 Behavior

- The declared minimum maps to the declared maximum.
- The declared maximum maps to the declared minimum.
- Intermediate values are reflected around the range midpoint.
- Output values remain inside the declared range.

Inversion must not assume a zero-based range.

For example, an image with range `[10, 210]` must invert around those endpoints rather than around zero or the dtype maximum.

### 12.3 Channel behavior

Grayscale images have their intensity values inverted.

RGB and BGR images have all three color components inverted independently.

RGBA and BGRA images have their color components inverted while retaining alpha unchanged.

### 12.4 Conversion behavior

If the declared range has fractional boundaries and the source dtype is integer, the normal integer rounding and clipping policy applies.

The output retains the source dtype and declared range.

## 13. Intensity rescaling

### 13.1 Purpose

Intensity rescaling maps a caller-selected input interval into the full declared `PixelValueRange`.

This differs from brightness and contrast adjustment because it performs an explicit linear remapping between two ranges.

The output interval is always the frame's existing declared range.

The function does not return a different `PixelValueRange`.

### 13.2 Mathematical definition

Let:

- `input_minimum` be the requested input interval minimum.
- `input_maximum` be the requested input interval maximum.
- `output_minimum` be the frame's declared minimum.
- `output_maximum` be the frame's declared maximum.

First clamp the input:

```python
clipped = clip(I, input_minimum, input_maximum)
```

Normalize:

```python
normalized = (
    clipped - input_minimum
) / (
    input_maximum - input_minimum
)
```

Remap:

```python
O = output_minimum + normalized * (
    output_maximum - output_minimum
)
```

### 13.3 Input-range contract

The caller must provide a `PixelValueRange` instance.

The implementation must convert both input-range endpoints to float64 and calculate the span using those converted values.

Endpoint conversion failures, including overflow during conversion, raise `ValueError`.

The converted endpoints and span must all be finite.

The converted span must remain strictly positive.

If conversion produces a zero span because the endpoints are indistinguishable in float64, or if the span overflows float64, raise `ValueError`.

No intensity rescaling may proceed using an invalid or numerically collapsed input interval.

The implementation must not infer the input interval from:

- Image minimum and maximum.
- Image histogram.
- Dtype limits.
- Percentiles.
- Sensor metadata.

Automatic estimation is deferred.

### 13.4 Identity behavior

If the supplied input interval is exactly equal to the frame's declared `PixelValueRange`, the operation must return an independent copy with exact source pixel values.

### 13.5 Alpha behavior

Only color components are rescaled.

For RGBA and BGRA, alpha is preserved unchanged.

### 13.6 Output behavior

The source dtype, pixel format, and declared value range remain unchanged.

The standard output conversion policy applies.

## 14. Binary thresholding

### 14.1 Supported input

The initial implementation supports only:

```python
PixelFormat.GRAYSCALE
```

RGB, BGR, RGBA, and BGRA inputs must raise `ValueError`.

The operation must not silently convert color images to grayscale.

### 14.2 Mathematical definition

For a grayscale pixel `I` and threshold `T`:

```python
O = maximum if I >= T else minimum
```

Where the minimum and maximum come from the frame's declared `PixelValueRange`.

The comparison is inclusive.

A pixel exactly equal to the threshold is assigned the maximum output value.

### 14.3 Threshold validation

The threshold must:

- Be a real numeric scalar.
- Not be a boolean.
- Be finite.
- Be within the declared `PixelValueRange`, including its endpoints.

A threshold outside the declared range raises `ValueError`.

### 14.4 Output

The output remains:

- Grayscale.
- The same dtype as the source.
- The same declared `PixelValueRange`.

For integer input, the two binary output values are the smallest and largest representable integers contained within the declared `PixelValueRange`.

For float32 input, the two binary output values are the smallest and largest representable float32 values contained within the declared `PixelValueRange`.

The float32 representability policy in Section 8.2 applies to threshold outputs as well.

The threshold operation requires at least two distinct representable output values in the source dtype. If the declared range contains fewer than two distinct representable values, raise `ValueError`; otherwise the result could not encode two distinct binary classes.

The output must remain inside the original declared range.

The operation must create a new independently owned `ImageFrame`.

### 14.5 Non-goals

This operation does not calculate a threshold automatically.

It does not perform:

- Otsu thresholding.
- Adaptive thresholding.
- Local threshold estimation.
- Multi-level thresholding.
- Probability-based segmentation.

These are separate segmentation and image-analysis capabilities.

## 15. Identity, ownership, and immutability

Every successful operation must return a new `ImageFrame`.

The source frame's pixel contents must remain unchanged throughout processing.

The output must preserve:

- Source pixel format.
- Source dtype.
- Source declared value range.
- Source alpha values where applicable.

The output must:

- Own independent memory.
- Not share memory with the source.
- Expose read-only pixel storage.
- Retain immutable backing storage.

Identity parameters must not bypass output ownership requirements.

The existing `ImageFrame` constructor must be used to establish output storage and immutability guarantees.

No operation may modify its source frame in place.

## 16. Validation and error behavior

All public operations must perform runtime validation.

### 16.1 Frame validation

The input must be an `ImageFrame`.

Invalid frame types raise `TypeError`.

### 16.2 Numeric scalar validation

Numeric parameters must accept Python real numbers and supported NumPy real numeric scalars.

Runtime validation uses `numbers.Real` as the accepted numeric scalar interface.

Supported values include:

- Python integers.
- Python floating-point numbers.
- NumPy signed and unsigned integer scalars.
- NumPy floating-point scalars.
- Other scalar implementations registered as `numbers.Real`.

Reject:

- Python booleans.
- NumPy booleans.
- Strings.
- Zero-dimensional or higher-dimensional arrays.
- Complex numbers.
- `decimal.Decimal` values.
- Arbitrary non-numeric objects.

Booleans must be explicitly rejected before numeric processing because Python `bool` is a subclass of `int`.

After type validation, convert the parameter to a Python `float` representing float64 precision.

If conversion raises an exception or produces a non-finite value, raise `ValueError`.

The conversion follows float64 precision; exact representation of every accepted `Real` value is not guaranteed.

### 16.3 Operation-specific validation

Brightness:

- Offset must be finite.
- Positive and negative offsets are permitted.

Contrast:

- Factor must be finite.
- Factor must be greater than or equal to zero.

Gamma:

- Gamma must be finite.
- Gamma must be strictly greater than zero.

Intensity inversion:

- No additional parameters.

Intensity rescaling:

- Input interval must be a `PixelValueRange`.
- Range endpoints and span must be safely representable as finite float64 values.

Thresholding:

- Threshold must be finite.
- Threshold must lie inside the declared frame range.
- Frame format must be `GRAYSCALE`.
- The declared range must contain at least two distinct values representable in the source dtype.

### 16.4 Numerical errors

The implementation must verify that computed results contain only finite values.

Non-finite intermediate output raises `ValueError`.

The implementation must not silently convert invalid values to minimum or maximum intensities.

All NumPy arithmetic must use controlled floating-point error handling. Operations that can overflow, divide by zero, or produce invalid results must execute under an explicit NumPy floating-point error policy, such as `numpy.errstate`.

Low-level NumPy floating-point warnings must not leak as unhandled `RuntimeWarning` instances. The implementation must verify intermediate results with finite-value checks after arithmetic.

If an operation produces NaN or infinity, it must raise the documented `ValueError`.

Floating-point underflow that produces a finite result, including zero where mathematically appropriate, is permitted. It must not be confused with overflow or invalid arithmetic.

Tests must verify that numerical overflow is handled correctly when Python warnings are treated as errors.

### 16.5 Allocation errors

Memory allocation failures must not be suppressed.

The implementation must not return a partially initialized or invalid `ImageFrame`.

## 17. Implementation architecture

The implementation will use NumPy only.

Pillow is not required for pointwise arithmetic.

No additional production dependency is needed.

### 17.1 Proposed internal responsibilities

The module should separate these responsibilities:

1. Frame validation.
2. Numeric scalar validation.
3. Declared-range extraction.
4. Color-channel selection.
5. Float64 arithmetic.
6. Alpha preservation.
7. Output finite-value validation.
8. Integer rounding and clipping.
9. Float32 representable-bound calculation, clipping, and conversion.
10. Construction of the final `ImageFrame`.

### 17.2 Shared transformation pipeline

Brightness, contrast, gamma, inversion, and intensity rescaling can reuse a common internal transformation pipeline.

That pipeline must:

- Convert input color channels to float64.
- Apply a deterministic mathematical function.
- Preserve alpha separately.
- Validate intermediate results.
- Convert results according to the original dtype and declared range.
- Return an independently owned `ImageFrame`.

The common pipeline must not introduce hidden behavior that changes the semantics of an individual operation.

Identity parameters must use a direct independent-copy path rather than executing unnecessary arithmetic.

The following parameters define exact identity behavior:

- Brightness offset equals zero.
- Contrast factor equals one.
- Gamma equals one.
- Intensity input range exactly equals the frame's declared `PixelValueRange`.

These paths must still construct a new independently owned `ImageFrame`.

They must preserve every source pixel value exactly, including float32 values.

### 17.3 Thresholding

Thresholding can use the same output conversion and image-construction policy.

However, its explicit grayscale-only restriction and requirement for two distinct representable output levels must be enforced before processing.

### 17.4 No implicit in-place modification

All intermediate operations must avoid mutation of `ImageFrame.pixels`.

Output construction must go through the existing `ImageFrame` validation and ownership contract.

## 18. Testing requirements

Create:

`tests/unit/test_photometric.py`

The test suite must verify all public operations and their numerical guarantees.

### 18.1 Public API

Verify:

- All six operations are importable.
- Public signatures use explicit parameters.
- Numeric parameters reject booleans.
- NumPy numeric scalars are accepted where they implement `numbers.Real`.
- Runtime type validation works as documented.

### 18.2 Supported representation matrix

For brightness, contrast, gamma, inversion, and intensity rescaling, parameterize tests across:

- All five pixel formats.
- All three supported dtypes.

Verify:

- Output shape.
- Output dtype.
- Pixel format preservation.
- Declared range preservation.
- Finite output values.
- Valid output numerical range.
- Source immutability.
- Output ownership.

Thresholding must be tested separately across all three dtypes using grayscale frames.

### 18.3 Brightness tests

Verify:

- Positive offset.
- Negative offset.
- Zero offset identity.
- Saturation at declared minimum.
- Saturation at declared maximum.
- uint8 behavior.
- uint16 behavior.
- float32 behavior.
- Fractional offsets.
- Ties-to-even integer rounding.
- Non-finite parameter rejection.
- Boolean parameter rejection.
- Overflow and non-finite intermediate handling.

### 18.4 Contrast tests

Verify:

- Factor zero.
- Factor one identity.
- Factor between zero and one.
- Factor greater than one.
- Correct midpoint calculation.
- Contrast expansion and compression.
- Saturation at both declared endpoints.
- Nonzero and fractional declared range boundaries.
- Negative factor rejection.
- Non-finite factor rejection.
- Boolean factor rejection.
- Very large finite factors that cause non-finite intermediate results.

### 18.5 Gamma tests

Verify:

- Gamma between zero and one.
- Gamma equal to one identity.
- Gamma greater than one.
- Exact or tolerance-based numerical reference values.
- Normalization using nonzero declared minima.
- Non-default numerical ranges.
- uint8 behavior.
- uint16 behavior.
- float32 behavior.
- Zero gamma rejection.
- Negative gamma rejection.
- Non-finite gamma rejection.
- Boolean gamma rejection.

### 18.6 Inversion tests

Verify:

- Minimum maps to maximum.
- Maximum maps to minimum.
- Intermediate values are reflected around the range midpoint.
- uint8 inversion.
- uint16 inversion.
- float32 inversion.
- Nonzero declared minima.
- Fractional declared boundaries.
- RGB/BGR channel order preservation.
- Alpha preservation.

### 18.7 Intensity rescaling tests

Verify:

- Normal linear remapping.
- Input values below the selected interval.
- Input values above the selected interval.
- Exact input endpoints.
- Non-default declared output ranges.
- Nonzero input-range minima.
- Identity when input range equals the declared image range.
- Fractional input intervals.
- Invalid input-range type.
- Input-range finite-value checks.
- Output dtype and range preservation.
- Alpha preservation.
- Distinct large integer endpoints that collapse to the same float64 value, such as `2**60` and `2**60 + 1`.
- Finite endpoints whose difference overflows float64.
- Rejection when endpoint conversion overflows float64.

### 18.8 Threshold tests

Verify:

- Values below threshold.
- Values equal to threshold.
- Values above threshold.
- Minimum and maximum binary outputs.
- Integer input.
- Floating-point input.
- Nonzero declared minima.
- Fractional declared boundaries.
- Threshold equal to declared minimum.
- Threshold equal to declared maximum.
- Threshold outside the declared range.
- Boolean threshold rejection.
- Non-finite threshold rejection.
- RGB/BGR/RGBA/BGRA rejection.
- Integer ranges that do not contain two distinct representable values.
- Float32 ranges that do not contain two distinct representable values.
- Float32 binary output endpoints for `PixelValueRange(0.0, 0.1)` and `PixelValueRange(0.9, 1.0)`.

### 18.9 Alpha preservation tests

For RGBA and BGRA across all three supported dtypes, verify:

- Brightness adjustment preserves alpha exactly.
- Contrast adjustment preserves alpha exactly.
- Gamma adjustment preserves alpha exactly.
- Inversion preserves alpha exactly.
- Intensity rescaling preserves alpha exactly.
- Transparent color channels are processed according to the selected operation.
- No alpha premultiplication or compositing occurs.
- Source alpha is never modified.

### 18.10 Ownership and immutability

For every operation, verify:

- A new `ImageFrame` is returned.
- Output does not share memory with the source.
- Source pixels remain unchanged.
- Output pixels are read-only.
- Output backing storage cannot be made writable through exposed views.
- Identity operations still return independent storage and preserve exact pixel values.

### 18.11 Adversarial inputs

Test:

- Invalid frame types.
- Python booleans.
- NumPy booleans.
- Strings.
- Zero-dimensional and higher-dimensional arrays used as scalar parameters.
- Complex numbers.
- `decimal.Decimal` values.
- NaN.
- Positive and negative infinity.
- Very large finite scalar parameters.
- Invalid `PixelValueRange` arguments where applicable.
- Numerical intermediate overflow.
- Numerical operations while Python warnings are treated as errors.

Tests must use deterministic nonzero pixel patterns.

Expected values should be mathematically derived and should not simply duplicate implementation code.

Specific boundary fixtures must include:

```python
# Non-representable float32 maximum boundary.
PixelValueRange(0.0, 0.1)

# Non-representable float32 minimum boundary.
PixelValueRange(0.9, 1.0)

# Distinct integer endpoints that collapse when converted to float64.
PixelValueRange(2**60, 2**60 + 1)
```

## 19. Alternatives considered

### Direct arithmetic in source dtype

Rejected.

Unsigned integer operations can overflow or wrap, and implicit type-promotion rules are not an adequate substitute for a documented numerical contract.

### float32 intermediate calculations

Rejected as the default.

Although adequate for many image operations, float64 provides additional headroom and precision for intensity calculations and range remapping.

### float64 intermediate calculations

Accepted.

This provides a consistent arithmetic path for uint8, uint16, and float32 input representations.

### Pillow point operations

Deferred.

NumPy already provides the required arithmetic primitives and is an existing production dependency.

A Pillow-specific point-operation path would add backend coupling without a demonstrated benefit.

### scikit-image exposure operations

Deferred.

Scikit-image provides established implementations for operations such as gamma correction and intensity rescaling.

However, adding scikit-image solely for these basic operations would increase the dependency surface.

Our implementation will provide a project-owned contract, using established mathematical definitions while preserving the existing `ImageFrame` guarantees.

### Automatic histogram-based adjustment

Deferred.

Histogram-dependent enhancement requires different input statistics, normalization assumptions, and potentially different behavior across images.

It belongs in a separate enhancement decision.

## 20. Consequences

### Positive

- Basic photometric operations become available across all existing image formats and dtypes.
- No additional production dependency is needed.
- Mathematical behavior is explicit.
- Numerical processing is independent of implicit unsigned arithmetic.
- Integer rounding and saturation are consistent.
- The declared `PixelValueRange` remains stable.
- Alpha is preserved exactly.
- Color channel ordering is maintained.
- Output ownership and immutability remain consistent with the existing image model.
- The module creates a foundation for later enhancement and preprocessing pipelines.

### Trade-offs

- Float64 intermediates require additional memory compared with direct uint8 or float32 arithmetic.
- Integer output is quantized after every standalone operation.
- Contrast and brightness adjustments can saturate highlights or shadows.
- Gamma adjustment uses stored component values rather than linear-light color.
- Per-channel RGB/BGR operations can change perceived hue when channel intensities change by different relative amounts.
- Thresholding is initially restricted to grayscale images.
- Histogram-dependent enhancement is not included.

### Composition behavior

Photometric operations are standalone transformations.

Applying multiple operations sequentially introduces an output conversion and quantization boundary after each operation.

For example:

```python
adjust_brightness(
    adjust_contrast(frame, factor=1.5),
    offset=10,
)
```

is not guaranteed to produce bit-identical pixels to a hypothetical fused operation that combines both transformations and rounds only once.

This behavior is intentional: each public operation returns a valid `ImageFrame` with its declared dtype and numerical range.

A future composition API may define different execution and quantization semantics.

## 21. Future considerations

The following capabilities should be evaluated separately:

- Logarithmic transformation.
- Sigmoid contrast adjustment.
- Histogram calculation and visualization.
- Histogram equalization.
- CLAHE.
- Otsu thresholding.
- Adaptive thresholding.
- Multi-level thresholding.
- Histogram matching.
- Automatic exposure estimation.
- White balance.
- Brightness/contrast operations in alternate color spaces.
- HSV saturation and hue adjustment.
- Linear-light RGB processing.
- Color encoding and transfer-function metadata.
- Fused photometric operation pipelines.
- LUT acceleration for uint8 and uint16 inputs.
- GPU and batched photometric operations.
- Performance benchmarks against scikit-image and OpenCV.

These features must not be added to the initial module without a separate design review.

## 22. References

1. NumPy 2.5 documentation — Data type promotion:
   https://numpy.org/doc/stable/reference/arrays.promotion.html

2. NumPy documentation — Universal functions:
   https://numpy.org/doc/stable/reference/ufuncs.html

3. scikit-image 0.26 documentation — Exposure operations:
   https://scikit-image.org/docs/stable/api/skimage.exposure.html

4. scikit-image documentation — Image adjustment and transformations:
   https://scikit-image.org/docs/stable/user_guide/transforming_image_data.html

5. OpenCV documentation — Changing contrast, brightness, and gamma:
   https://docs.opencv.org/5.0/tutorials/core/basic_linear_transform/basic_linear_transform.html

6. NumPy documentation — `nextafter`:
   https://numpy.org/doc/stable/reference/generated/numpy.nextafter.html

7. NumPy documentation — Floating-point error handling with `errstate`:
   https://numpy.org/doc/stable/reference/generated/numpy.errstate.html
