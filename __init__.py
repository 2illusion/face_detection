"""
Face Detection Package
======================
Pure NumPy implementation of face detection using template matching.
"""

from .face_detector import FaceDetector
from .utils import create_heatmap, find_top_n_matches, overlay_heatmap

__version__ = "1.0.0"
__all__ = ['FaceDetector', 'create_heatmap', 'find_top_n_matches', 'overlay_heatmap']
