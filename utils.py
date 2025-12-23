"""
Utility Functions for Face Detection
====================================
Helper functions for image processing and visualization.
"""

import numpy as np


def create_heatmap(correlation_map, colormap='hot'):
    """
    Create a color heatmap from correlation map.
    
    Args:
        correlation_map: 2D array of correlation values
        colormap: Color scheme ('hot', 'jet', 'gray')
        
    Returns:
        RGB image array of the heatmap
    """
    # Normalize to 0-1
    min_val = np.min(correlation_map)
    max_val = np.max(correlation_map)
    
    if max_val - min_val > 0:
        normalized = (correlation_map - min_val) / (max_val - min_val)
    else:
        normalized = np.zeros_like(correlation_map)
    
    # Create RGB heatmap
    h, w = normalized.shape
    heatmap = np.zeros((h, w, 3), dtype=np.uint8)
    
    if colormap == 'hot':
        # Hot colormap: black -> red -> yellow -> white
        heatmap[..., 0] = np.clip(normalized * 3 * 255, 0, 255).astype(np.uint8)
        heatmap[..., 1] = np.clip((normalized - 0.33) * 3 * 255, 0, 255).astype(np.uint8)
        heatmap[..., 2] = np.clip((normalized - 0.67) * 3 * 255, 0, 255).astype(np.uint8)
    elif colormap == 'jet':
        # Simplified jet colormap
        heatmap[..., 0] = np.clip(np.where(normalized > 0.5, (normalized - 0.5) * 2 * 255, 0), 0, 255).astype(np.uint8)
        heatmap[..., 1] = np.clip(np.where(normalized < 0.5, normalized * 2 * 255, (1 - normalized) * 2 * 255), 0, 255).astype(np.uint8)
        heatmap[..., 2] = np.clip(np.where(normalized < 0.5, (0.5 - normalized) * 2 * 255, 0), 0, 255).astype(np.uint8)
    else:  # gray
        gray = (normalized * 255).astype(np.uint8)
        heatmap[..., 0] = gray
        heatmap[..., 1] = gray
        heatmap[..., 2] = gray
    
    return heatmap


def overlay_heatmap(image, heatmap, alpha=0.5):
    """
    Overlay a heatmap on an image.
    
    Args:
        image: Original RGB image
        heatmap: RGB heatmap image
        alpha: Blend factor (0 = only image, 1 = only heatmap)
        
    Returns:
        Blended image
    """
    # Resize heatmap to match image if needed
    if image.shape[:2] != heatmap.shape[:2]:
        from face_detector import FaceDetector
        heatmap = FaceDetector.resize_image(heatmap, image.shape[0], image.shape[1])
    
    # Blend
    result = (image * (1 - alpha) + heatmap * alpha).astype(np.uint8)
    return result


def draw_text_simple(img_array, text, x, y, color=(255, 255, 255), scale=1):
    """
    Draw simple block text on an image (very basic implementation).
    
    Args:
        img_array: Image to draw on
        text: Text string to draw
        x, y: Position (top-left corner)
        color: RGB color tuple
        scale: Size scale factor
        
    Returns:
        Image with text drawn
    """
    # Simple 5x7 pixel font for digits and basic characters
    font = {
        '0': [[1,1,1], [1,0,1], [1,0,1], [1,0,1], [1,1,1]],
        '1': [[0,1,0], [1,1,0], [0,1,0], [0,1,0], [1,1,1]],
        '2': [[1,1,1], [0,0,1], [1,1,1], [1,0,0], [1,1,1]],
        '3': [[1,1,1], [0,0,1], [1,1,1], [0,0,1], [1,1,1]],
        '4': [[1,0,1], [1,0,1], [1,1,1], [0,0,1], [0,0,1]],
        '5': [[1,1,1], [1,0,0], [1,1,1], [0,0,1], [1,1,1]],
        '6': [[1,1,1], [1,0,0], [1,1,1], [1,0,1], [1,1,1]],
        '7': [[1,1,1], [0,0,1], [0,0,1], [0,0,1], [0,0,1]],
        '8': [[1,1,1], [1,0,1], [1,1,1], [1,0,1], [1,1,1]],
        '9': [[1,1,1], [1,0,1], [1,1,1], [0,0,1], [1,1,1]],
        '.': [[0,0,0], [0,0,0], [0,0,0], [0,0,0], [0,1,0]],
        ':': [[0,0,0], [0,1,0], [0,0,0], [0,1,0], [0,0,0]],
        ' ': [[0,0,0], [0,0,0], [0,0,0], [0,0,0], [0,0,0]],
    }
    
    char_width = 3 * scale + scale  # character width + spacing
    char_height = 5 * scale
    
    curr_x = x
    for char in text:
        if char in font:
            pattern = font[char]
            for row_idx, row in enumerate(pattern):
                for col_idx, pixel in enumerate(row):
                    if pixel:
                        px = curr_x + col_idx * scale
                        py = y + row_idx * scale
                        # Draw scaled pixel
                        for dx in range(scale):
                            for dy in range(scale):
                                if 0 <= py + dy < img_array.shape[0] and 0 <= px + dx < img_array.shape[1]:
                                    img_array[py + dy, px + dx] = color
        curr_x += char_width
    
    return img_array


def find_top_n_matches(correlation_map, n=5, min_distance=50):
    """
    Find the top N matches in the correlation map.
    
    Args:
        correlation_map: 2D correlation values
        n: Number of matches to find
        min_distance: Minimum distance between matches (to avoid duplicates)
        
    Returns:
        List of (y, x, score) tuples for top matches
    """
    matches = []
    map_copy = correlation_map.copy()
    
    for _ in range(n):
        # Find maximum
        max_idx = np.unravel_index(np.argmax(map_copy), map_copy.shape)
        max_val = map_copy[max_idx]
        
        if max_val <= 0:
            break
            
        matches.append((max_idx[0], max_idx[1], max_val))
        
        # Zero out region around this match
        y, x = max_idx
        y_min = max(0, y - min_distance)
        y_max = min(map_copy.shape[0], y + min_distance)
        x_min = max(0, x - min_distance)
        x_max = min(map_copy.shape[1], x + min_distance)
        map_copy[y_min:y_max, x_min:x_max] = 0
    
    return matches


def compute_image_pyramid(image, levels=4, scale_factor=0.5):
    """
    Create an image pyramid for multi-scale processing.
    
    Args:
        image: Input image array
        levels: Number of pyramid levels
        scale_factor: Scale factor between levels
        
    Returns:
        List of images at different scales
    """
    from face_detector import FaceDetector
    
    pyramid = [image]
    current = image
    
    for _ in range(levels - 1):
        new_h = int(current.shape[0] * scale_factor)
        new_w = int(current.shape[1] * scale_factor)
        
        if new_h < 10 or new_w < 10:
            break
            
        current = FaceDetector.resize_image(current, new_h, new_w)
        pyramid.append(current)
    
    return pyramid
