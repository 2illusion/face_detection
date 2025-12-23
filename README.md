# Face Detection using NumPy

A pure NumPy implementation of face detection using template matching with Normalized Cross-Correlation (NCC).

## Features

- **Pure NumPy Implementation**: All image processing and detection algorithms use only NumPy (PIL is used only for image I/O)
- **Template Matching**: Uses Normalized Cross-Correlation for robust matching
- **Multi-Scale Detection**: Optional multi-scale search for better accuracy
- **Configurable Parameters**: Adjustable template scale, bounding box expansion, and line thickness

## Requirements

- Python 3.6+
- NumPy
- Pillow (PIL) - for image loading/saving only

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Command Line

```bash
# Basic usage
python main.py <group_image> <portrait_image> [output_image]

# Example
python main.py group_photo.jpg portrait.jpg result.jpg
```

### Python API

```python
import numpy as np
from PIL import Image
from face_detector import FaceDetector

# Load images
group_image = np.array(Image.open("group_photo.jpg"))
portrait_image = np.array(Image.open("portrait.jpg"))

# Create detector
detector = FaceDetector(
    template_scale=0.08,   # Size of template relative to image width
    box_expand=0.3,        # Expand bounding box by this factor
    box_thickness=5        # Bounding box line thickness
)

# Run detection
result = detector.detect(group_image, portrait_image)

# Access results
print(f"Match position: {result['position']}")
print(f"Correlation score: {result['score']}")
print(f"Bounding box: {result['box']}")

# Save result image
Image.fromarray(result['result_image']).save("result.jpg")
```

### Multi-Scale Detection

For better accuracy, use multi-scale detection:

```python
result = detector.detect_multi_scale(
    group_image, 
    portrait_image,
    scales=[0.06, 0.08, 0.10, 0.12]
)

print(f"Best scale: {result['best_scale']}")
```

## How It Works

### Algorithm Overview

1. **Grayscale Conversion**: Convert both images to grayscale using the luminosity method
   ```
   Gray = 0.299*R + 0.587*G + 0.114*B
   ```

2. **Face Extraction**: Extract the central region from the portrait image (assumes face is centered)

3. **Template Resizing**: Resize the face template to match expected face size in the group photo

4. **Normalized Cross-Correlation (NCC)**: Slide the template across the group image and compute NCC at each position
   ```
   NCC = Σ[(I - μI) * (T - μT)] / (σI * σT * N)
   ```
   Where:
   - I = image window
   - T = template
   - μ = mean
   - σ = standard deviation
   - N = number of pixels

5. **Best Match Detection**: Find the position with the highest correlation score

6. **Bounding Box**: Draw a red bounding box around the detected face

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `template_scale` | 0.08 | Size of template relative to group image width |
| `box_expand` | 0.3 | Factor to expand bounding box around detected face |
| `box_thickness` | 5 | Thickness of bounding box line in pixels |

## Project Structure

```
face_detection_project/
├── face_detector.py    # Main face detection module
├── main.py             # Command-line runner script
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Limitations

- Works best when the face in the portrait is clearly visible and front-facing
- Performance depends on accurate `template_scale` parameter
- Computationally intensive for large images (pure Python implementation)
- May struggle with significant pose or lighting variations

## Tips for Best Results

1. **Adjust `template_scale`**: If faces in the group photo are larger/smaller, adjust this parameter
2. **Use multi-scale detection**: For unknown face sizes, use `detect_multi_scale()`
3. **Portrait quality**: Use a clear, front-facing portrait for the reference image
4. **Image resolution**: Higher resolution images may need larger `template_scale` values

## License

MIT License
