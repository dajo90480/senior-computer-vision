# ADR 0007 — Image Histograms and Intensity Distributions

- **Status:** Accepted
- **Date:** 2026-12-28
- **Decision scope:** Deterministic channel-wise histogram computation for ImageFrame.

## 1. Context

The computer vision foundation currently supports:

- Immutable ImageFrame representations.
- Five pixel formats: GRAYSCALE, RGB, BGR, RGBA, BGRA.
- Three storage dtypes: uint8, uint16, float32.
- Explicit PixelValueRange declarations.
- PNG image decoding and encoding.
- Spatial transformations and resizing.
- Pointwise photometric transformations and binary thresholding.

The next capability is image intensity analysis.

Histograms provide a quantitative representation of pixel intensity distributions and establish a foundation for later image enhancement, threshold selection, and statistical analysis.

The implementation must retain the existing image representation and numerical contracts.

## 2. Goals

The implementation must:

1. Calculate deterministic per-channel intensity histograms.
2. Support all existing image formats and dtypes.
3. Respect the declared PixelValueRange.
4. Define exact default binning behavior.
5. Support caller-selected histogram resolution.
6. Preserve channel ordering.
7. Exclude alpha from histogram calculations.
8. Return validated, independently owned, immutable histogram results.
9. Avoid modifying source ImageFrame instances.
10. Require no additional production dependency.

## 3. Non-goals

This decision does not introduce:

- Histogram equalization.
- CLAHE or adaptive histogram equalization.
- Otsu threshold selection.
- Adaptive thresholding.
- Histogram matching.
- Automatic exposure correction.
- Automatic white balance.
- Color-space conversion.
- Image entropy or other statistical feature extraction.
- GPU histogram computation.
- Batched histogram processing.

These capabilities will be considered separately.

## 4. Module and public API

Create:

src/vision_engineering/histograms.py

Public API:

```python
@dataclass(frozen=True, slots=True)
class ImageHistogram:
    counts: NDArray[np.int64]
    bin_edges: NDArray[np.float64]
    channel_names: tuple[str, ...]
    pixel_count: int
```

Expose:

```python
def compute_histogram(
    frame: ImageFrame,
    *,
    bins: int | None = None,
) -> ImageHistogram:
    ...
```

The API must use explicit keyword-only configuration.

## 5. Histogram representation

The histogram result contains:

- `counts`: two-dimensional integer array.
- `bin_edges`: one-dimensional float64 array.
- `channel_names`: immutable tuple identifying each channel.
- `pixel_count`: number of spatial pixels represented in each channel histogram.

The counts array has shape:

```python
(number_of_channels, number_of_bins)
```

The bin-edge array has shape:

```python
(number_of_bins + 1,)
```

For each channel:

```python
counts[channel].sum() == pixel_count
```

Histogram counts use nonnegative int64 values.

The result arrays must be independently owned and immutable.

The ImageHistogram constructor must validate its fields and reject invalid shapes, types, dimensions, and inconsistent metadata.

## 6. Channel semantics

Histogram computation follows the source pixel format.

| Pixel format | Channel names            |
| ------------ | ------------------------ |
| GRAYSCALE    | ("gray",)                |
| RGB          | ("red", "green", "blue") |
| BGR          | ("blue", "green", "red") |
| RGBA         | ("red", "green", "blue") |
| BGRA         | ("blue", "green", "red") |

Each channel is processed independently.

RGB and BGR channel data must not be reordered.

For RGBA and BGRA, alpha is excluded entirely.

The pixel count refers to spatial pixels, not the total number of stored channel values.

No grayscale conversion or alpha compositing is performed.

## 7. Default binning behavior

When `bins=None`:

### 7.1 uint8

Use one histogram bin for every representable integer intensity inside the declared PixelValueRange.

The first valid integer is:

```python
ceil(value_range.minimum)
```

The last valid integer is:

```python
floor(value_range.maximum)
```

Bin edges are centered on integer intensity values, with half-unit boundaries.

### 7.2 uint16

Use the same exact discrete-integer policy as uint8.

This produces one bin per representable integer intensity within the declared range.

### 7.3 float32

Use 256 equal-width bins spanning the declared PixelValueRange.

The bin edges must be finite, strictly increasing float64 values.

## 8. Explicit bin configuration

When the caller supplies `bins`, it must be a positive integer.

Supported parameter types:

- Python integers.
- NumPy integer scalars.

Reject:

- Booleans.
- NumPy booleans.
- Floating-point values.
- Strings.
- Arrays.
- Complex values.
- Zero or negative values.

An explicit bin count overrides the default binning policy.

The requested number of bins is applied uniformly across the declared PixelValueRange.

Bin edges must be calculated using float64 arithmetic.

Every source pixel must contribute to exactly one bin.

The rightmost edge is inclusive, consistent with NumPy histogram behavior.

## 9. Numerical behavior

Histogram computation must:

- Use the validated source pixel representation.
- Respect the declared PixelValueRange.
- Never modify source pixels.
- Produce deterministic counts.
- Return int64 counts.
- Avoid silently discarding pixels.
- Validate that the resulting bin edges are finite and strictly increasing.

The implementation must control numerical error behavior explicitly.

If valid histogram edges cannot be represented or constructed, raise ValueError.

Memory allocation failures must not be suppressed.

## 10. Result ownership and immutability

Every successful histogram computation returns a new ImageHistogram.

Its arrays must:

- Own independent memory.
- Not share memory with ImageFrame.pixels.
- Be read-only.
- Use immutable backing storage.
- Remain unchanged after subsequent source operations.

The constructor must establish these guarantees rather than relying only on caller discipline.

## 11. Validation and error behavior

### Frame validation

The frame parameter must be an ImageFrame.

Invalid frame types raise TypeError.

### Bin validation

Invalid bin types raise TypeError.

Non-positive bin counts raise ValueError.

### Histogram result validation

ImageHistogram must reject:

- Non-array counts or edges.
- Incorrect array dimensionality.
- Non-integer counts.
- Negative counts.
- Non-finite bin edges.
- Non-monotonic bin edges.
- Mismatched channel metadata.
- Inconsistent pixel counts.
- Invalid channel names.
- Invalid pixel_count values.

## 12. Implementation architecture

The module will use NumPy only.

Responsibilities:

1. Frame validation.
2. Bin-count validation.
3. Default bin-count determination.
4. Integer histogram edge generation.
5. Float32 histogram edge generation.
6. Channel selection.
7. Per-channel histogram computation.
8. Result validation.
9. Immutable array construction.

No automatic image conversion is permitted.

No additional production dependency is required.

## 13. Testing requirements

Create:

tests/unit/test_histograms.py

Tests must verify:

### Public API

- ImageHistogram construction.
- Histogram computation.
- Invalid frame types.
- Invalid bin configurations.

### Representation matrix

Test all five pixel formats and all three supported dtypes.

### Channel behavior

- Independent RGB channels.
- Independent BGR channels.
- Alpha exclusion.
- Correct channel-name ordering.
- Transparent pixels still contribute their stored color values.

### Default binning

- uint8 exact discrete bins.
- uint16 exact discrete bins.
- float32 default 256-bin behavior.
- Nonzero declared minima.
- Fractional declared boundaries.

### Explicit binning

- One bin.
- Multiple bins.
- Exact bin boundaries.
- Rightmost-edge inclusion.
- Invalid bin counts.

### Numerical correctness

- Known reference histograms.
- Empty bins.
- Constant-valued images.
- Images with repeated intensity values.
- Boundary intensity values.
- Count conservation for every channel.

### Immutability and ownership

- Independent output arrays.
- No shared memory with source pixels.
- Read-only arrays.
- Immutable backing storage.
- Source immutability.

### Adversarial validation

- Boolean bin counts.
- NumPy boolean bin counts.
- Floating-point bin counts.
- Complex values.
- Strings.
- Zero-dimensional arrays.
- Negative bin counts.
- Invalid histogram result shapes.
- Non-finite bin edges.
- Non-monotonic edges.
- Negative histogram counts.
- Inconsistent pixel_count metadata.

Tests must use deterministic input patterns and independently derived expected counts.

## 14. Consequences

### Positive

- Quantitative image intensity analysis becomes available.
- Histograms retain original channel semantics.
- Alpha is excluded consistently.
- Integer formats receive exact discrete intensity bins by default.
- Floating-point images receive configurable distribution resolution.
- The implementation reuses the existing ImageFrame model.
- No new production dependency is introduced.

### Trade-offs

- Exact uint16 histograms may contain many bins.
- Float32 histograms depend on the selected bin resolution.
- Per-channel histograms do not directly represent cross-channel correlations.
- Histograms discard spatial relationships between pixels.
- Histogram computation requires additional memory for intermediate counts and output arrays.

## 15. Future considerations

Potential follow-on capabilities:

- Normalized histograms and probability distributions.
- Cumulative distribution functions.
- Histogram visualization.
- Image mean, variance, and standard deviation.
- Image entropy.
- Histogram equalization.
- CLAHE.
- Otsu thresholding.
- Histogram matching.
- Automatic exposure analysis.

These capabilities require separate design decisions.
