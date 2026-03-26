"""Vehicle detection module"""

from typing import List, Tuple, Dict
import numpy as np
from ultralytics import YOLO


class VehicleDetector:
    """Detect vehicles (cars, trucks, buses, etc.) using YOLO"""
    
    VEHICLE_CLASSES = {
        'car': 2,
        'truck': 7,
        'bus': 5,
        'motorcycle': 3,
        'bicycle': 1
    }
    
    def __init__(self, model_path: str = "yolov8n.pt", device: str = "cuda"):
        """
        Initialize vehicle detector
        
        Args:
            model_path: Path to YOLO model weights
            device: Device to run inference on (cuda or cpu)
        """
        self.model = YOLO(model_path)
        self.device = device
        self.model.to(device)
    
    def detect(self, image: np.ndarray, confidence: float = 0.5) -> List[Dict]:
        """
        Detect vehicles in image
        
        Args:
            image: Input image (BGR format)
            confidence: Confidence threshold
            
        Returns:
            List of detections with bbox, class, and confidence
        """
        results = self.model.predict(image, conf=confidence, device=self.device)
        
        detections = []
        
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = result.names[class_id]
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'class': class_name,
                    'confidence': conf,
                    'class_id': class_id,
                    'area': (x2 - x1) * (y2 - y1)
                })
        
        return detections
    
    def filter_vehicles(self, detections: List[Dict]) -> List[Dict]:
        """Filter to keep only vehicle detections"""
        vehicle_ids = set(self.VEHICLE_CLASSES.values())
        return [d for d in detections if d.get('class_id') in vehicle_ids]
    
    def get_vehicle_count(self, detections: List[Dict]) -> int:
        """Get count of detected vehicles"""
        return len(self.filter_vehicles(detections))
    
    def get_bounding_boxes(self, detections: List[Dict]) -> List[Tuple]:
        """Extract bounding boxes from detections"""
        return [tuple(d['bbox']) for d in detections]
