"""Main detection pipeline"""

from typing import Union, List, Dict, Optional
import cv2
import numpy as np
from pathlib import Path

from src.detectors import VehicleDetector, ParkingDetector
from src.utils import VideoHandler, Visualizer, AnnotationManager, load_config


class ParkingLotDetectionPipeline:
    """Complete pipeline for parking lot detection"""
    
    def __init__(self, config_path: str = None, device: str = "cuda"):
        """
        Initialize the detection pipeline
        
        Args:
            config_path: Path to configuration YAML
            device: Device to run on (cuda or cpu)
        """
        self.config = load_config(config_path)
        self.device = device
        
        # Initialize detectors
        vehicle_model = self.config.get('model.vehicle_detector', 'yolov8n.pt')
        parking_model = self.config.get('model.parking_detector', 'yolov8n.pt')
        
        self.vehicle_detector = VehicleDetector(vehicle_model, device)
        self.parking_detector = ParkingDetector(parking_model, device)
        
        # Initialize utilities
        self.video_handler = VideoHandler(self.config)
        self.visualizer = Visualizer(self.config)
        self.annotation_manager = AnnotationManager()
    
    def detect_image(self, image_path: str, 
                    save_output: bool = True) -> Dict:
        """
        Detect objects in a single image
        
        Args:
            image_path: Path to input image
            save_output: Whether to save annotated image
            
        Returns:
            Dictionary with detection results
        """
        # Load image
        image = self.video_handler.read_image(image_path)
        
        # Run detections
        vehicle_detections = self.vehicle_detector.detect(
            image, 
            confidence=self.config.get('detection.min_vehicle_confidence', 0.5)
        )
        parking_detections = self.parking_detector.detect(
            image,
            confidence=self.config.get('detection.min_space_confidence', 0.5)
        )
        
        # Get statistics
        occupancy_stats = self.parking_detector.get_occupancy_status(parking_detections)
        vehicle_count = len(vehicle_detections)
        
        # Visualize
        annotated = self.visualizer.draw_detections(image, vehicle_detections)
        annotated = self.visualizer.draw_detections(annotated, parking_detections)
        annotated = self.visualizer.draw_statistics(
            annotated, vehicle_count,
            occupancy_stats['occupied'],
            occupancy_stats['empty']
        )
        
        # Save output
        if save_output:
            output_path = self._save_output(annotated, Path(image_path).stem)
        else:
            output_path = None
        
        return {
            'image_path': image_path,
            'vehicles': {
                'count': vehicle_count,
                'detections': vehicle_detections
            },
            'parking_spaces': {
                'detections': parking_detections,
                'occupancy': occupancy_stats
            },
            'annotated_image_path': output_path,
            'annotated_image': annotated
        }
    
    def detect_video(self, video_path: str, 
                    save_output: bool = True,
                    max_frames: int = None) -> Dict:
        """
        Detect objects in video
        
        Args:
            video_path: Path to input video
            save_output: Whether to save output video
            max_frames: Maximum frames to process (None for all)
            
        Returns:
            Dictionary with detection results
        """
        all_detections = []
        frame_count = 0
        
        # Get fps and create writer if needed
        first_frame = True
        writer = None
        fps = None
        
        for frame, frame_id, fps in self.video_handler.read_video(video_path):
            if max_frames and frame_id >= max_frames:
                break
            
            # Resize if needed
            frame = self.video_handler.resize_frame(frame)
            
            # Run detections
            vehicle_detections = self.vehicle_detector.detect(frame)
            parking_detections = self.parking_detector.detect(frame)
            
            # Visualize
            annotated = self.visualizer.draw_detections(frame, vehicle_detections)
            annotated = self.visualizer.draw_detections(annotated, parking_detections)
            
            stats = self.parking_detector.get_occupancy_status(parking_detections)
            annotated = self.visualizer.draw_statistics(
                annotated, len(vehicle_detections),
                stats['occupied'], stats['empty']
            )
            
            # Save frame data
            all_detections.append({
                'frame_id': frame_id,
                'vehicles': len(vehicle_detections),
                'occupied': stats['occupied'],
                'empty': stats['empty']
            })
            
            # Write output video
            if save_output:
                if first_frame:
                    height, width = annotated.shape[:2]
                    writer = self.video_handler.create_writer(
                        f"output/detections/{Path(video_path).stem}_detected.mp4",
                        fps, (width, height)
                    )
                    first_frame = False
                
                self.video_handler.write_frame(writer, annotated)
            
            frame_count += 1
        
        if writer:
            self.video_handler.release_writer(writer)
        
        return {
            'video_path': video_path,
            'frames_processed': frame_count,
            'fps': fps,
            'detections': all_detections,
            'output_video': f"output/detections/{Path(video_path).stem}_detected.mp4" if save_output else None
        }
    
    def detect_camera(self, camera_id: int = 0, 
                     duration: int = None) -> Dict:
        """
        Real-time detection from camera
        
        Args:
            camera_id: Camera device ID
            duration: Duration in seconds (None for continuous)
            
        Returns:
            Dictionary with detection results
        """
        frame_count = 0
        start_time = None
        
        cv2.namedWindow('Parking Lot Detection', cv2.WINDOW_AUTOSIZE)
        
        try:
            for frame, frame_id, fps in self.video_handler.read_camera(camera_id):
                # Run detections
                vehicle_detections = self.vehicle_detector.detect(frame)
                parking_detections = self.parking_detector.detect(frame)
                
                # Visualize
                annotated = self.visualizer.draw_detections(frame, vehicle_detections)
                annotated = self.visualizer.draw_detections(annotated, parking_detections)
                
                stats = self.parking_detector.get_occupancy_status(parking_detections)
                annotated = self.visualizer.draw_statistics(
                    annotated, len(vehicle_detections),
                    stats['occupied'], stats['empty']
                )
                
                # Display
                cv2.imshow('Parking Lot Detection', annotated)
                
                frame_count += 1
                
                # Check for exit
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cv2.destroyAllWindows()
        
        return {
            'camera_id': camera_id,
            'frames_processed': frame_count,
            'fps': fps
        }
    
    def _save_output(self, image: np.ndarray, filename: str) -> str:
        """Save output image"""
        Path("output/detections").mkdir(parents=True, exist_ok=True)
        output_path = f"output/detections/{filename}_detected.jpg"
        cv2.imwrite(output_path, image)
        return output_path
