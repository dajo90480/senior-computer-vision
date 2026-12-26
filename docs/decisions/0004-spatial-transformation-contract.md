# ADR 0004: Spatial Transformation Contract

## Status

Accepted

## Date

2026-12-25

## Context

The platform currently supports:

- Validated image representations through ImageFrame.
- Explicit pixel-format representation through PixelFormat.
- RGB/BGR and RGBA/BGRA channel reordering.
- PNG image decoding and encoding.
- Immutable, independently owned image pixel storage.

The next engineering capability is spatial image transformation.

Spatial transformations rearrange, extract, or reposition existing pixels without necessarily changing their numerical values.

These operations must preserve the existing ImageFrame contract, including pixel format, dtype, numerical value range, and independent immutable memory ownership.

A dedicated transformation layer is necessary to prevent image-processing functionality from becoming coupled to image representation and file I/O.

## Decision

### 1. Transformation Architecture

Spatial transformations will be implemented in a dedicated module:

    src/vision_engineering/transforms.py

The module will operate on validated ImageFrame instances.

The initial public operations will be:

- crop_image()
- flip_horizontal()
- flip_vertical()
- rotate_90_clockwise()
- rotate_180()
- rotate_90_counterclockwise()

Each operation will return a new independently owned ImageFrame.

The source ImageFrame must never be modified.

### 2. Coordinate System and Pixel Indexing

The platform will use the following image coordinate convention:

- Origin is at the top-left corner.
- X increases from left to right.
- Y increases from top to bottom.
- Width represents the horizontal dimension.
- Height represents the vertical dimension.
- Array indexing follows NumPy's row-column convention: pixels[y, x].

An image with width W and height H has valid pixel coordinates:

    0 <= x < W
    0 <= y < H

The platform will distinguish pixel coordinates from crop-region boundaries.

### 3. Cropping

The public cropping interface will be:

    crop_image(frame, x, y, width, height)

The requested rectangle uses half-open boundaries:

    Horizontal: [x, x + width)
    Vertical:   [y, y + height)

Requirements:

- The input must be an ImageFrame.
- X and Y must be non-negative integers.
- Width and height must be positive integers.
- Python integers and NumPy integer scalars are accepted.
- Boolean values, including NumPy boolean scalars, are rejected.
- The crop region must remain entirely inside the source image.
- A crop extending outside the image must raise ValueError.
- Zero-width or zero-height crops are invalid.
- The implementation must not silently clip, pad, or resize the requested region.
- The output dimensions must equal the requested width and height.

The resulting image pixel array will follow the existing HW or HWC representation according to its PixelFormat.

### 4. Horizontal and Vertical Flipping

The platform will support two independent operations.

#### Horizontal flipping

The horizontal pixel order is reversed.

For every output coordinate:

    output[y, x] = input[y, W - 1 - x]

#### Vertical flipping

The vertical pixel order is reversed.

For every output coordinate:

    output[y, x] = input[H - 1 - y, x]

Requirements:

- Image dimensions must remain unchanged.
- PixelFormat must remain unchanged.
- Pixel dtype must remain unchanged.
- PixelValueRange must remain unchanged.
- Every output pixel must correspond exactly to its source pixel.
- Channel ordering and alpha information must remain unchanged.

### 5. Rotation

The platform will support three exact right-angle rotations.

#### 90 degrees clockwise

The image is rotated clockwise from the viewer's perspective.

Output dimensions:

    output height = input width
    output width = input height

#### 180 degrees

The image is rotated by 180 degrees.

Output dimensions remain unchanged.

#### 90 degrees counterclockwise

The image is rotated counterclockwise from the viewer's perspective.

Output dimensions:

    output height = input width
    output width = input height

All rotations must use exact pixel rearrangement without interpolation.

Only the explicitly named rotation operations are supported initially.

Arbitrary-angle rotations, interpolation, affine transformations, and perspective transformations are outside this decision's scope.

### 6. Pixel and Metadata Preservation

Every spatial transformation must preserve:

- PixelFormat.
- NumPy dtype.
- PixelValueRange.
- All original pixel numerical values.
- Channel ordering.
- Alpha-channel values and positions.

No operation may implicitly:

- Normalize pixel values.
- Clip pixel values.
- Rescale pixel values.
- Convert color encodings.
- Create or remove channels.
- Change pixel data types.

### 7. Memory Ownership and Immutability

Every transformation must return an independently owned ImageFrame.

The implementation must not:

- Modify the original input frame.
- Expose shared mutable storage between source and destination.
- Weaken the existing immutable pixel-storage guarantees.

NumPy operations that produce views or negative-stride arrays must be materialized through the ImageFrame construction boundary.

The resulting ImageFrame must retain independently owned, immutable pixel storage.

The transformed output must preserve its logical image dimensions and pixel values, even when the intermediate NumPy operation changes memory strides.

### 8. Input Validation and Error Handling

All transformation operations must validate their input frame.

Error behavior:

- Invalid ImageFrame inputs raise TypeError.
- Non-integer crop coordinates raise TypeError.
- Boolean crop coordinates and dimensions raise TypeError.
- Negative crop coordinates raise ValueError.
- Zero or negative crop dimensions raise ValueError.
- Crop regions extending outside the source image raise ValueError.

No operation will silently correct invalid parameters.

### 9. Supported Image Representations

Spatial transformations must work with all existing ImageFrame representations:

- GRAYSCALE
- RGB
- BGR
- RGBA
- BGRA

The transformations must correctly handle both two-dimensional grayscale arrays and three-dimensional HWC color arrays.

The implementation must not assume that every image has three or four channels.

### 10. Dependencies

NumPy will provide the initial transformation functionality.

No additional production dependencies are required.

OpenCV and other image-processing libraries will be evaluated separately when their capabilities are needed.

### 11. Testing Requirements

The implementation must be validated through unit tests covering:

- Correct crop coordinates and dimensions.
- Half-open crop boundary behavior.
- Invalid coordinates and dimensions.
- Out-of-bounds cropping.
- Horizontal and vertical flipping.
- Clockwise, counterclockwise, and 180-degree rotations.
- Non-square image rotation dimensions.
- Grayscale and HWC color images.
- All supported PixelFormat values.
- uint8, uint16, and float32 preservation.
- Alpha-channel preservation.
- PixelValueRange preservation.
- Source-image immutability.
- Independent output memory ownership.
- Read-only output pixel storage.

Tests must use deterministic image fixtures with distinguishable pixel values so incorrect transformations cannot pass simply because the test image contains repeated or identical values.

## Consequences

### Positive

- Predictable and deterministic spatial transformations.
- Exact pixel preservation.
- Consistent behavior across supported pixel formats.
- Strong separation of image representation and transformation logic.
- Reusable transformations without introducing additional dependencies.
- Explicit handling of crop boundaries and rotation orientation.
- Preserved immutable memory ownership.

### Trade-offs

- Every transformation creates independent output storage.
- Resizing and interpolation are intentionally excluded.
- Crop regions must be specified explicitly.
- Some advanced geometric operations will require additional architecture decisions.

## Future Considerations

- Image resizing and interpolation.
- Affine transformations.
- Perspective transformations.
- Image registration.
- Geometric image augmentation.
- GPU-accelerated transformations.
- Batched transformations.
- Transformation composition and pipelines.
- Coordinate mapping between original and transformed images.
- Landmark and bounding-box transformation support.
