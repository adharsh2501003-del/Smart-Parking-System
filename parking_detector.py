"""Parking space detection module"""

from typing import List, Dict
import numpy as np
from ultralytics import YOLO


class ParkingDetector:
    """Detect parking spaces and their occupancy status"""
    
    SPACE_CLASSES = {
        'empty': 0,
        'occupied': 1
    }
    
    def __init__(self, model_path: str = "yolov8n.pt", device: str = "cuda"):
        """
        Initialize parking detector
        
        Args:
            model_path: Path to YOLO model weights
            device: Device to run inference on (cuda or cpu)
        """
        self.model = YOLO(model_path)
        self.device = device
        self.model.to(device)
    
    def detect(self, image: np.ndarray, confidence: float = 0.5) -> List[Dict]:
        """
        Detect parking spaces and their status
        
        Args:
            image: Input image (BGR format)
            confidence: Confidence threshold
            
        Returns:
            List of parking space detections with status
        """
        results = self.model.predict(image, conf=confidence, device=self.device)
        
        detections = []
        
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                
                # Determine occupancy status
                is_occupied = 'occupied' in class_name.lower()
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'class': class_name,
                    'is_occupied': is_occupied,
                    'confidence': conf,
                    'class_id': class_id,
                    'area': (x2 - x1) * (y2 - y1)
                })
        
        return detections
    
    def get_occupancy_status(self, detections: List[Dict]) -> Dict[str, int]:
        """
        Get parking occupancy statistics
        
        Args:
            detections: List of parking space detections
            
        Returns:
            Dictionary with occupied and empty counts
        """
        occupied = sum(1 for d in detections if d['is_occupied'])
        empty = sum(1 for d in detections if not d['is_occupied'])
        
        return {
            'occupied': occupied,
            'empty': empty,
            'total': len(detections),
            'occupancy_rate': (occupied / len(detections) * 100) if detections else 0
        }
    
    def filter_occupied(self, detections: List[Dict]) -> List[Dict]:
        """Filter to keep only occupied spaces"""
        return [d for d in detections if d['is_occupied']]
    
    def filter_empty(self, detections: List[Dict]) -> List[Dict]:
        """Filter to keep only empty spaces"""
        return [d for d in detections if not d['is_occupied']]
