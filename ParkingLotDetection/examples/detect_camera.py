"""Example: Real-time camera detection"""

from src.pipeline import ParkingLotDetectionPipeline


def main():
    """Run parking lot detection from camera"""
    
    # Initialize pipeline
    pipeline = ParkingLotDetectionPipeline(device="cuda")
    
    print("Running real-time detection from camera...")
    print("Press 'q' to exit")
    
    # Run detection (camera 0, duration = None for continuous)
    results = pipeline.detect_camera(camera_id=0, duration=None)
    
    # Print results
    print(f"\n=== Camera Detection Results ===")
    print(f"Frames processed: {results['frames_processed']}")
    print(f"FPS: {results['fps']:.1f}")


if __name__ == "__main__":
    main()
