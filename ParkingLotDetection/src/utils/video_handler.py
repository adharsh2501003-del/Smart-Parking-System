"""Video handling utilities"""

import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Iterator
import os


class VideoHandler:
    """Handle video input/output operations"""
    
    def __init__(self, config: dict = None):
        """Initialize video handler"""
        self.config = config or {}
        self.video_writer = None
    
    def read_video(self, video_path: str) -> Iterator[Tuple[np.ndarray, int, float]]:
        """
        Read video frame by frame
        
        Args:
            video_path: Path to video file
            
        Yields:
            frame: Video frame
            frame_id: Frame number
            fps: Frames per second
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        frame_id = 0
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_skip = self.config.get('video', {}).get('frame_skip', 1)
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            if frame_id % frame_skip == 0:
                yield frame, frame_id, fps
            
            frame_id += 1
        
        cap.release()
    
    def read_image(self, image_path: str) -> np.ndarray:
        """Read single image"""
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        return image
    
    def read_camera(self, camera_id: int = 0) -> Iterator[Tuple[np.ndarray, int, float]]:
        """
        Read from webcam
        
        Args:
            camera_id: Camera device id
            
        Yields:
            frame: Camera frame
            frame_id: Frame number
            fps: Frames per second
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open camera: {camera_id}")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_id = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                yield frame, frame_id, fps
                frame_id += 1
        finally:
            cap.release()
    
    def create_writer(self, output_path: str, fps: float, 
                     frame_size: Tuple[int, int]) -> cv2.VideoWriter:
        """Create video writer"""
        codec = self.config.get('video', {}).get('codec', 'mp4v')
        fourcc = cv2.VideoWriter_fourcc(*codec)
        
        writer = cv2.VideoWriter(output_path, fourcc, fps, frame_size)
        
        if not writer.isOpened():
            raise ValueError(f"Cannot create video writer: {output_path}")
        
        return writer
    
    def write_frame(self, writer: cv2.VideoWriter, frame: np.ndarray):
        """Write frame to video"""
        writer.write(frame)
    
    def release_writer(self, writer: cv2.VideoWriter):
        """Release video writer"""
        if writer:
            writer.release()
    
    @staticmethod
    def resize_frame(frame: np.ndarray, max_width: int = 1920, 
                    max_height: int = 1440) -> np.ndarray:
        """Resize frame if it exceeds maximum dimensions"""
        height, width = frame.shape[:2]
        
        if width > max_width or height > max_height:
            scale = min(max_width / width, max_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            frame = cv2.resize(frame, (new_width, new_height))
        
        return frame
