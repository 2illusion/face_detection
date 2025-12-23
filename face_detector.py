"""
Face Detection and Matching using NumPy
========================================
A pure NumPy implementation of face detection using template matching
with Normalized Cross-Correlation (NCC).

Author: Claude
License: MIT
"""

import numpy as np


class FaceDetector:
    """
    Face detector using template matching with Normalized Cross-Correlation.
    
    This class provides methods to find matching faces between a reference
    portrait and a group photo using only NumPy operations.
    """
    
    def __init__(self, template_scale=0.08, box_expand=0.3, box_thickness=5):
        """
        Initialize the face detector.
        
        Args:
            template_scale: Size of template relative to target image width (default: 0.08)
            box_expand: Factor to expand bounding box around detected face (default: 0.3)
            box_thickness: Thickness of bounding box line in pixels (default: 5)
        """
        self.template_scale = template_scale
        self.box_expand = box_expand
        self.box_thickness = box_thickness
    
    @staticmethod
    def rgb_to_grayscale(img_array):
        """
        Convert RGB image to grayscale using luminosity method.
        
        Args:
            img_array: NumPy array of shape (H, W, 3) with RGB values
            
        Returns:
            NumPy array of shape (H, W) with grayscale values
        """
        # Luminosity method: 0.299*R + 0.587*G + 0.114*B
        return np.dot(img_array[..., :3], [0.299, 0.587, 0.114]).astype(np.float64)
    
    @staticmethod
    def resize_image(img_array, new_height, new_width):
        """
        Resize image using nearest-neighbor interpolation.
        
        Args:
            img_array: Input image array
            new_height: Target height
            new_width: Target width
            
        Returns:
            Resized image array
        """
        old_height, old_width = img_array.shape[:2]
        
        # Create coordinate maps
        row_indices = (np.arange(new_height) * old_height / new_height).astype(int)
        col_indices = (np.arange(new_width) * old_width / new_width).astype(int)
        
        # Clip to valid range
        row_indices = np.clip(row_indices, 0, old_height - 1)
        col_indices = np.clip(col_indices, 0, old_width - 1)
        
        # Use advanced indexing to resize
        return img_array[row_indices][:, col_indices]
    
    @staticmethod
    def normalize(arr):
        """
        Normalize array to zero mean and unit variance.
        
        Args:
            arr: Input array
            
        Returns:
            Normalized array
        """
        arr = arr.astype(np.float64)
        mean = np.mean(arr)
        std = np.std(arr)
        if std == 0:
            return arr - mean
        return (arr - mean) / std
    
    def normalized_cross_correlation(self, image, template, verbose=True):
        """
        Compute Normalized Cross-Correlation between image and template.
        
        Args:
            image: Grayscale image array to search in
            template: Grayscale template array to search for
            verbose: Whether to print progress (default: True)
            
        Returns:
            Correlation map of shape (H-h+1, W-w+1)
        """
        img_h, img_w = image.shape
        tmpl_h, tmpl_w = template.shape
        
        # Output dimensions
        out_h = img_h - tmpl_h + 1
        out_w = img_w - tmpl_w + 1
        
        # Normalize template once
        template_norm = self.normalize(template)
        template_size = tmpl_h * tmpl_w
        
        # Result array
        result = np.zeros((out_h, out_w), dtype=np.float64)
        
        if verbose:
            print(f"Scanning image ({out_h}x{out_w} positions)...")
        
        # Slide template across image
        step = max(1, out_h // 20)  # Progress indicator
        
        for y in range(out_h):
            if verbose and y % step == 0:
                print(f"  Progress: {100*y//out_h}%")
            for x in range(out_w):
                # Extract window
                window = image[y:y+tmpl_h, x:x+tmpl_w]
                # Normalize window
                window_norm = self.normalize(window)
                # Compute NCC
                result[y, x] = np.sum(template_norm * window_norm) / template_size
        
        if verbose:
            print("  Progress: 100%")
        
        return result
    
    @staticmethod
    def extract_face_region(img_array, margin=0.15):
        """
        Extract the central face region from a portrait image.
        
        Args:
            img_array: Portrait image array
            margin: Margin to crop from edges (default: 0.15)
            
        Returns:
            Cropped face region
        """
        h, w = img_array.shape[:2]
        
        margin_h = int(h * margin)
        margin_w = int(w * margin)
        
        return img_array[margin_h:h-margin_h, margin_w:w-margin_w]
    
    @staticmethod
    def draw_bounding_box(img_array, x, y, width, height, color=(255, 0, 0), thickness=5):
        """
        Draw a bounding box on an image using NumPy operations.
        
        Args:
            img_array: Image array to draw on (modified in place)
            x, y: Top-left corner coordinates
            width, height: Box dimensions
            color: RGB tuple for box color (default: red)
            thickness: Line thickness in pixels
            
        Returns:
            Image array with bounding box drawn
        """
        img_h, img_w = img_array.shape[:2]
        
        # Ensure coordinates are within bounds
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        x2 = max(0, min(x + width, img_w - 1))
        y2 = max(0, min(y + height, img_h - 1))
        
        # Draw rectangle sides
        img_array[y:y+thickness, x:x2] = color      # Top
        img_array[y2-thickness:y2, x:x2] = color    # Bottom
        img_array[y:y2, x:x+thickness] = color      # Left
        img_array[y:y2, x2-thickness:x2] = color    # Right
        
        return img_array
    
    def detect(self, group_image, portrait_image, verbose=True):
        """
        Find the face in group_image that best matches the portrait_image.
        
        Args:
            group_image: NumPy array of group photo (RGB)
            portrait_image: NumPy array of portrait/reference photo (RGB)
            verbose: Whether to print progress (default: True)
            
        Returns:
            Dictionary containing:
                - 'position': (x, y) of match
                - 'score': correlation score
                - 'box': (x, y, width, height) of bounding box
                - 'result_image': group image with bounding box drawn
        """
        if verbose:
            print(f"Group image size: {group_image.shape}")
            print(f"Portrait image size: {portrait_image.shape}")
        
        # Convert to grayscale
        group_gray = self.rgb_to_grayscale(group_image)
        portrait_gray = self.rgb_to_grayscale(portrait_image)
        
        # Extract face region from portrait
        face_template = self.extract_face_region(portrait_gray)
        
        # Resize template to appropriate size for the group photo
        template_width = int(group_image.shape[1] * self.template_scale)
        template_height = int(template_width * face_template.shape[0] / face_template.shape[1])
        
        if verbose:
            print(f"Template size: {template_height}x{template_width}")
        
        face_template_resized = self.resize_image(face_template, template_height, template_width)
        
        # Perform template matching
        if verbose:
            print("Performing template matching...")
        correlation_map = self.normalized_cross_correlation(group_gray, face_template_resized, verbose)
        
        # Find best match
        max_idx = np.unravel_index(np.argmax(correlation_map), correlation_map.shape)
        max_val = correlation_map[max_idx]
        
        match_y, match_x = max_idx
        
        if verbose:
            print(f"Best match at position: ({match_x}, {match_y})")
            print(f"Correlation score: {max_val:.4f}")
        
        # Calculate bounding box
        box_width = template_width
        box_height = template_height
        
        # Expand box to include full face
        box_x = int(match_x - box_width * self.box_expand / 2)
        box_y = int(match_y - box_height * self.box_expand / 2)
        box_width = int(box_width * (1 + self.box_expand))
        box_height = int(box_height * (1 + self.box_expand))
        
        # Draw bounding box
        result_image = group_image.copy()
        result_image = self.draw_bounding_box(
            result_image, box_x, box_y, box_width, box_height,
            color=(255, 0, 0), thickness=self.box_thickness
        )
        
        return {
            'position': (match_x, match_y),
            'score': max_val,
            'box': (box_x, box_y, box_width, box_height),
            'result_image': result_image,
            'correlation_map': correlation_map
        }
    
    def detect_multi_scale(self, group_image, portrait_image, scales=None, verbose=True):
        """
        Find matching face using multi-scale template matching.
        
        Args:
            group_image: NumPy array of group photo (RGB)
            portrait_image: NumPy array of portrait/reference photo (RGB)
            scales: List of scales to try (default: [0.06, 0.08, 0.10, 0.12])
            verbose: Whether to print progress
            
        Returns:
            Best match result dictionary
        """
        if scales is None:
            scales = [0.06, 0.08, 0.10, 0.12]
        
        best_result = None
        best_score = -1
        
        original_scale = self.template_scale
        
        for scale in scales:
            if verbose:
                print(f"\n--- Trying scale: {scale} ---")
            
            self.template_scale = scale
            result = self.detect(group_image, portrait_image, verbose=verbose)
            
            if result['score'] > best_score:
                best_score = result['score']
                best_result = result
                best_result['best_scale'] = scale
        
        self.template_scale = original_scale
        
        if verbose:
            print(f"\nBest scale: {best_result['best_scale']} with score: {best_score:.4f}")
        
        return best_result
