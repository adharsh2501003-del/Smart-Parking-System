"""Visualization utilities for detection results"""

import cv2
import numpy as np
from typing import List, Tuple, Dict


class Visualizer:
    """Visualize detection results on images"""
    
    # Color palette (BGR format)
    COLORS = {
        'vehicle': (0, 255, 0),      # Green
        'occupied': (0, 0, 255),      # Red
        'empty': (0, 255, 0),         # Green
        'text': (255, 255, 255),      # White
        'background': (0, 0, 0)       # Black
    }
    
    def __init__(self, config: dict = None):
        """Initialize visualizer"""
        self.config = config or {}
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_size = self.config.get('display', {}).get('font_size', 0.6)
        self.line_thickness = self.config.get('display', {}).get('line_thickness', 2)
    
    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Draw detection boxes on frame
        
        Args:
            frame: Input frame
            detections: List of detection dictionaries
            
        Returns:
            Annotated frame
        """
        frame_copy = frame.copy()
        
        for detection in detections:
            frame_copy = self._draw_box(frame_copy, detection)
            frame_copy = self._draw_label(frame_copy, detection)
        
        return frame_copy
    
    def _draw_box(self, frame: np.ndarray, detection: Dict) -> np.ndarray:
        """Draw bounding box"""
        x1, y1, x2, y2 = map(int, detection['bbox'])
        detection_class = detection.get('class', 'unknown')
        
        # Select color based on class
        if 'occupied' in detection_class.lower():
            color = self.COLORS['occupied']
        elif 'empty' in detection_class.lower():
            color = self.COLORS['empty']
        else:
            color = self.COLORS['vehicle']
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, self.line_thickness)
        return frame
    
    def _draw_label(self, frame: np.ndarray, detection: Dict) -> np.ndarray:
        """Draw label text"""
        x1, y1, x2, y2 = map(int, detection['bbox'])
        confidence = detection.get('confidence', 0)
        detection_class = detection.get('class', 'unknown')
        
        label = f"{detection_class}: {confidence:.2f}"
        
        # Get text size for background
        (text_width, text_height), _ = cv2.getTextSize(
            label, self.font, self.font_size, 1
        )
        
        # Draw background
        cv2.rectangle(
            frame,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 5, y1),
            self.COLORS['background'],
            -1
        )
        
        # Draw text
        cv2.putText(
            frame, label,
            (x1 + 2, y1 - 5),
            self.font, self.font_size,
            self.COLORS['text'], 1
        )
        
        return frame
    
    def draw_statistics(self, frame: np.ndarray, 
                       vehicle_count: int, 
                       occupied_spaces: int,
                       empty_spaces: int) -> np.ndarray:
        """Draw statistics on frame"""
        height = frame.shape[0]
        y_offset = 30
        
        stats = [
            f"Vehicles: {vehicle_count}",
            f"Occupied: {occupied_spaces}",
            f"Empty: {empty_spaces}"
        ]
        
        for i, stat in enumerate(stats):
            y = height - (len(stats) - i) * y_offset
            
            # Background
            (text_width, text_height), _ = cv2.getTextSize(
                stat, self.font, self.font_size, 1
            )
            cv2.rectangle(
                frame, (5, y - text_height - 5),
                (10 + text_width, y + 5),
                self.COLORS['background'], -1
            )
            
            # Text
            cv2.putText(
                frame, stat, (10, y),
                self.font, self.font_size,
                self.COLORS['text'], 1
            )
        
        return frame
