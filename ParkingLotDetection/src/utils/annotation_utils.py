"""Annotation utilities for saving detection results"""

import json
import os
from typing import List, Dict
from pathlib import Path


class AnnotationManager:
    """Manage annotation saving in various formats"""
    
    def __init__(self, output_dir: str = "output/annotations"):
        """Initialize annotation manager"""
        self.output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    def save_json(self, filename: str, detections: List[Dict], 
                  metadata: Dict = None):
        """Save detections as JSON"""
        output_data = {
            'detections': detections,
            'metadata': metadata or {}
        }
        
        filepath = os.path.join(self.output_dir, f"{filename}.json")
        
        with open(filepath, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        return filepath
    
    def save_yolo_format(self, filename: str, detections: List[Dict],
                        image_shape: tuple):
        """Save detections in YOLO format (normalized coordinates)"""
        height, width = image_shape[:2]
        
        lines = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            
            # Convert to YOLO format (center_x, center_y, width, height) normalized
            center_x = (x1 + x2) / (2 * width)
            center_y = (y1 + y2) / (2 * height)
            w = (x2 - x1) / width
            h = (y2 - y1) / height
            
            # Class ID (simplified)
            class_id = 0  # Can be extended
            
            line = f"{class_id} {center_x:.6f} {center_y:.6f} {w:.6f} {h:.6f}\n"
            lines.append(line)
        
        filepath = os.path.join(self.output_dir, f"{filename}.txt")
        
        with open(filepath, 'w') as f:
            f.writelines(lines)
        
        return filepath
    
    def save_xml(self, filename: str, detections: List[Dict],
                 image_path: str, image_shape: tuple):
        """Save detections in XML format (Pascal VOC style)"""
        height, width = image_shape[:2]
        
        xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<annotation>
    <folder>detections</folder>
    <filename>{os.path.basename(image_path)}</filename>
    <path>{image_path}</path>
    <source>
        <database>Parking Lot Detection</database>
    </source>
    <size>
        <width>{width}</width>
        <height>{height}</height>
        <depth>3</depth>
    </size>
    <segmented>0</segmented>
"""
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det['bbox'])
            class_name = det.get('class', 'unknown')
            confidence = det.get('confidence', 0)
            
            xml_content += f"""    <object>
        <name>{class_name}</name>
        <pose>Unspecified</pose>
        <truncated>0</truncated>
        <difficult>0</difficult>
        <confidence>{confidence:.2f}</confidence>
        <bndbox>
            <xmin>{x1}</xmin>
            <ymin>{y1}</ymin>
            <xmax>{x2}</xmax>
            <ymax>{y2}</ymax>
        </bndbox>
    </object>
"""
        
        xml_content += """</annotation>"""
        
        filepath = os.path.join(self.output_dir, f"{filename}.xml")
        
        with open(filepath, 'w') as f:
            f.write(xml_content)
        
        return filepath
