"""Example: Detect parking spaces in an image"""

from src.pipeline import ParkingLotDetectionPipeline


def main():
    """Run parking lot detection on image"""
    
    # Initialize pipeline
    pipeline = ParkingLotDetectionPipeline(device="cuda")
    
    # Example image path (replace with your image)
    image_path = "data/sample_parking_lot.jpg"
    
    # Run detection
    results = pipeline.detect_image(image_path, save_output=True)
    
    # Print results
    print(f"\n=== Detection Results ===")
    print(f"Image: {image_path}")
    print(f"\nVehicles detected: {results['vehicles']['count']}")
    print(f"\nParking Spaces:")
    print(f"  - Occupied: {results['parking_spaces']['occupancy']['occupied']}")
    print(f"  - Empty: {results['parking_spaces']['occupancy']['empty']}")
    print(f"  - Total: {results['parking_spaces']['occupancy']['total']}")
    print(f"  - Occupancy Rate: {results['parking_spaces']['occupancy']['occupancy_rate']:.1f}%")
    print(f"\nAnnotated image saved to: {results['annotated_image_path']}")


if __name__ == "__main__":
    main()
