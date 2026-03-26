"""Example: Detect parking spaces in a video"""

from src.pipeline import ParkingLotDetectionPipeline


def main():
    """Run parking lot detection on video"""
    
    # Initialize pipeline
    pipeline = ParkingLotDetectionPipeline(device="cuda")
    
    # Example video path (replace with your video)
    video_path = "data/parking_lot_video.mp4"
    
    # Run detection
    results = pipeline.detect_video(video_path, save_output=True)
    
    # Print results
    print(f"\n=== Video Detection Results ===")
    print(f"Video: {video_path}")
    print(f"Frames processed: {results['frames_processed']}")
    print(f"FPS: {results['fps']:.1f}")
    
    # Print statistics from first and last frames
    if results['detections']:
        first = results['detections'][0]
        last = results['detections'][-1]
        
        print(f"\nFirst Frame ({first['frame_id']}):")
        print(f"  - Vehicles: {first['vehicles']}")
        print(f"  - Occupied: {first['occupied']}, Empty: {first['empty']}")
        
        print(f"\nLast Frame ({last['frame_id']}):")
        print(f"  - Vehicles: {last['vehicles']}")
        print(f"  - Occupied: {last['occupied']}, Empty: {last['empty']}")
    
    print(f"\nOutput video saved to: {results['output_video']}")


if __name__ == "__main__":
    main()
