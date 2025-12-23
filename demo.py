import numpy as np
from PIL import Image
from face_detector import FaceDetector
from utils import create_heatmap, find_top_n_matches


def demo_basic_detection(group_path, portrait_path, output_path):
    """Run basic face detection."""
    print("\n" + "=" * 60)
    print("DEMO: Basic Face Detection")
    print("=" * 60)
    
    # Load images
    group_image = np.array(Image.open(group_path))
    portrait_image = np.array(Image.open(portrait_path))
    
    # Create detector
    detector = FaceDetector(template_scale=0.085)
    
    # Run detection
    result = detector.detect(group_image, portrait_image)
    
    # Save result
    Image.fromarray(result['result_image']).save(output_path, quality=95)
    
    print(f"\nResult saved to: {output_path}")
    print(f"Correlation score: {result['score']:.4f}")
    
    return result


def demo_multi_scale(group_path, portrait_path, output_path):
    """Run multi-scale face detection."""
    print("\n" + "=" * 60)
    print("DEMO: Multi-Scale Face Detection")
    print("=" * 60)
    
    # Load images
    group_image = np.array(Image.open(group_path))
    portrait_image = np.array(Image.open(portrait_path))
    
    # Create detector
    detector = FaceDetector()
    
    # Run multi-scale detection
    result = detector.detect_multi_scale(
        group_image, 
        portrait_image,
        scales=[0.06, 0.07, 0.08, 0.09, 0.10],
        verbose=True
    )
    
    # Save result
    Image.fromarray(result['result_image']).save(output_path, quality=95)
    
    print(f"\nResult saved to: {output_path}")
    print(f"Best scale: {result['best_scale']}")
    print(f"Correlation score: {result['score']:.4f}")
    
    return result


def demo_heatmap(group_path, portrait_path, output_path):
    """Generate correlation heatmap visualization."""
    print("\n" + "=" * 60)
    print("DEMO: Correlation Heatmap")
    print("=" * 60)
    
    # Load images
    group_image = np.array(Image.open(group_path))
    portrait_image = np.array(Image.open(portrait_path))
    
    # Create detector and run
    detector = FaceDetector(template_scale=0.085)
    result = detector.detect(group_image, portrait_image, verbose=False)
    
    # Create heatmap
    heatmap = create_heatmap(result['correlation_map'], colormap='hot')
    
    # Resize heatmap to match original image size
    heatmap_resized = detector.resize_image(heatmap, group_image.shape[0], group_image.shape[1])
    
    # Save heatmap
    Image.fromarray(heatmap_resized).save(output_path, quality=95)
    
    print(f"\nHeatmap saved to: {output_path}")
    
    return heatmap_resized


def demo_top_matches(group_path, portrait_path, output_path, n=3):
    """Find and display top N matches."""
    print("\n" + "=" * 60)
    print(f"DEMO: Top {n} Matches")
    print("=" * 60)
    
    # Load images
    group_image = np.array(Image.open(group_path))
    portrait_image = np.array(Image.open(portrait_path))
    
    # Create detector and run
    detector = FaceDetector(template_scale=0.085)
    result = detector.detect(group_image, portrait_image, verbose=False)
    
    # Find top matches
    top_matches = find_top_n_matches(result['correlation_map'], n=n, min_distance=100)
    
    # Draw boxes for all matches
    result_image = group_image.copy()
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    
    template_width = int(group_image.shape[1] * detector.template_scale)
    template_height = int(template_width * 1.2)  # Approximate face aspect ratio
    
    for i, (y, x, score) in enumerate(top_matches):
        color = colors[i % len(colors)]
        
        box_x = int(x - template_width * 0.15)
        box_y = int(y - template_height * 0.15)
        box_w = int(template_width * 1.3)
        box_h = int(template_height * 1.3)
        
        result_image = detector.draw_bounding_box(
            result_image, box_x, box_y, box_w, box_h,
            color=color, thickness=4
        )
        
        print(f"Match {i+1}: position=({x}, {y}), score={score:.4f}")
    
    # Save result
    Image.fromarray(result_image).save(output_path, quality=95)
    
    print(f"\nResult saved to: {output_path}")
    
    return top_matches


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python demo.py <group_image> <portrait_image>")
        print("\nThis will generate multiple output files demonstrating different features.")
        sys.exit(1)
    
    group_path = sys.argv[1]
    portrait_path = sys.argv[2]
    
    # Run demos
    demo_basic_detection(group_path, portrait_path, "result_basic.jpg")
    demo_multi_scale(group_path, portrait_path, "result_multiscale.jpg")
    demo_heatmap(group_path, portrait_path, "result_heatmap.jpg")
    demo_top_matches(group_path, portrait_path, "result_top_matches.jpg", n=3)
    
    print("\n" + "=" * 60)
    print("All demos completed!")
    print("=" * 60)
