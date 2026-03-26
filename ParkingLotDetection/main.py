#!/usr/bin/env python
"""
Main entry point for parking lot detection system
"""

import argparse
import sys
from pathlib import Path

from src.pipeline import ParkingLotDetectionPipeline


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Parking Lot and Vehicle Detection System"
    )
    
    parser.add_argument(
        'input', 
        help='Input image, video file, or camera ID (0 for default camera)'
    )
    
    parser.add_argument(
        '--type', 
        choices=['image', 'video', 'camera'],
        help='Input type (auto-detected if not specified)'
    )
    
    parser.add_argument(
        '--config',
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--device',
        choices=['cuda', 'cpu'],
        default='cuda',
        help='Device to run on'
    )
    
    parser.add_argument(
        '--output-dir',
        default='output/detections',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save output files'
    )
    
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='Maximum frames to process in video'
    )
    
    args = parser.parse_args()
    
    # Determine input type
    if args.type:
        input_type = args.type
    else:
        # Auto-detect
        try:
            input_id = int(args.input)
            input_type = 'camera'
        except ValueError:
            path = Path(args.input)
            if path.is_file():
                if path.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']:
                    input_type = 'image'
                elif path.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
                    input_type = 'video'
                else:
                    print(f"Unknown file type: {path.suffix}")
                    return 1
            else:
                print(f"File not found: {args.input}")
                return 1
    
    # Initialize pipeline
    try:
        pipeline = ParkingLotDetectionPipeline(
            config_path=args.config,
            device=args.device
        )
    except Exception as e:
        print(f"Error initializing pipeline: {e}")
        return 1
    
    # Run detection
    try:
        if input_type == 'image':
            print(f"Processing image: {args.input}")
            results = pipeline.detect_image(args.input, save_output=not args.no_save)
            
            print("\n=== Detection Results ===")
            print(f"Vehicles: {results['vehicles']['count']}")
            print(f"Occupied spaces: {results['parking_spaces']['occupancy']['occupied']}")
            print(f"Empty spaces: {results['parking_spaces']['occupancy']['empty']}")
            print(f"Occupancy rate: {results['parking_spaces']['occupancy']['occupancy_rate']:.1f}%")
            
            if results['annotated_image_path']:
                print(f"Output: {results['annotated_image_path']}")
        
        elif input_type == 'video':
            print(f"Processing video: {args.input}")
            results = pipeline.detect_video(
                args.input, 
                save_output=not args.no_save,
                max_frames=args.max_frames
            )
            
            print("\n=== Video Detection Results ===")
            print(f"Frames processed: {results['frames_processed']}")
            print(f"FPS: {results['fps']:.1f}")
            
            if results['output_video']:
                print(f"Output: {results['output_video']}")
        
        elif input_type == 'camera':
            camera_id = int(args.input)
            print(f"Starting camera detection (Camera ID: {camera_id})")
            print("Press 'q' to exit")
            
            results = pipeline.detect_camera(camera_id=camera_id)
            
            print("\n=== Camera Detection Results ===")
            print(f"Frames processed: {results['frames_processed']}")
            print(f"FPS: {results['fps']:.1f}")
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 0
    except Exception as e:
        print(f"Error during detection: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
