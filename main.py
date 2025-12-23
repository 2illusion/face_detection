#!/usr/bin/env python3
"""
Face Detection Runner
=====================
Main script to run face detection on images.

Usage:
    python main.py <group_image> <portrait_image> [output_image]
    
Example:
    python main.py group_photo.jpg portrait.jpg result.jpg
"""

import sys
import numpy as np
from PIL import Image
from face_detector import FaceDetector


def load_image(path):
    """Load an image file and return as NumPy array."""
    return np.array(Image.open(path))


def save_image(img_array, path, quality=95):
    """Save a NumPy array as an image file."""
    Image.fromarray(img_array).save(path, quality=quality)


def main():
    """Main function to run face detection."""
    
    # Parse command line arguments
    if len(sys.argv) < 3:
        print("Usage: python main.py <group_image> <portrait_image> [output_image]")
        print("\nExample:")
        print("  python main.py group_photo.jpg portrait.jpg result.jpg")
        sys.exit(1)
    
    group_image_path = sys.argv[1]
    portrait_image_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "face_detection_result.jpg"
    
    print("=" * 50)
    print("Face Detection using NumPy")
    print("=" * 50)
    
    # Load images
    print("\nLoading images...")
    try:
        group_image = load_image(group_image_path)
        portrait_image = load_image(portrait_image_path)
    except Exception as e:
        print(f"Error loading images: {e}")
        sys.exit(1)
    
    # Create detector and run detection
    print("\nInitializing face detector...")
    detector = FaceDetector(
        template_scale=0.085,  # Adjust based on expected face size
        box_expand=0.3,
        box_thickness=5
    )
    
    # Run detection
    print("\nRunning face detection...")
    result = detector.detect(group_image, portrait_image, verbose=True)
    
    # Save result
    print(f"\nSaving result to: {output_path}")
    save_image(result['result_image'], output_path)
    
    # Print summary
    print("\n" + "=" * 50)
    print("Results Summary")
    print("=" * 50)
    print(f"Match position: ({result['position'][0]}, {result['position'][1]})")
    print(f"Correlation score: {result['score']:.4f}")
    print(f"Bounding box: x={result['box'][0]}, y={result['box'][1]}, "
          f"w={result['box'][2]}, h={result['box'][3]}")
    print(f"Output saved to: {output_path}")
    print("=" * 50)
    
    return result


def run_multi_scale():
    """Run multi-scale detection for better accuracy."""
    
    if len(sys.argv) < 3:
        print("Usage: python main.py <group_image> <portrait_image> [output_image]")
        sys.exit(1)
    
    group_image_path = sys.argv[1]
    portrait_image_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "face_detection_result.jpg"
    
    print("=" * 50)
    print("Multi-Scale Face Detection using NumPy")
    print("=" * 50)
    
    # Load images
    print("\nLoading images...")
    group_image = load_image(group_image_path)
    portrait_image = load_image(portrait_image_path)
    
    # Create detector
    detector = FaceDetector()
    
    # Run multi-scale detection
    print("\nRunning multi-scale face detection...")
    result = detector.detect_multi_scale(
        group_image, 
        portrait_image,
        scales=[0.06, 0.08, 0.10, 0.12],
        verbose=True
    )
    
    # Save result
    print(f"\nSaving result to: {output_path}")
    save_image(result['result_image'], output_path)
    
    print("\n" + "=" * 50)
    print(f"Best match found at scale {result['best_scale']}")
    print(f"Correlation score: {result['score']:.4f}")
    print("=" * 50)
    
    return result


if __name__ == "__main__":
    main()
