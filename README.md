# Parking Lot and Vehicle Detection System

A comprehensive Python-based system for detecting vehicles and parking space occupancy using YOLOv8. This project provides real-time detection capabilities for parking lots with support for images, videos, and live camera feeds.

## Features

- **Vehicle Detection**: Detect cars, trucks, buses, motorcycles, and bicycles
- **Parking Space Detection**: Identify occupied vs. empty parking spaces
- **Real-time Processing**: Live detection from webcam or video files
- **Multiple Input Formats**: Support for images, videos, and camera feeds
- **Flexible Output**: Save annotated images/videos with detection results
- **Annotation Export**: Export results in JSON, YOLO, or XML formats
- **Easy Configuration**: YAML-based configuration system
- **GPU/CPU Support**: Run on CUDA-enabled GPUs or CPU

## Project Structure

```
ParkingLotDetection/
├── src/
│   ├── __init__.py
│   ├── pipeline.py              # Main detection pipeline
│   ├── detectors/
│   │   ├── __init__.py
│   │   ├── vehicle_detector.py  # Vehicle detection module
│   │   └── parking_detector.py  # Parking space detection module
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── config_loader.py     # Configuration management
│   │   ├── video_handler.py     # Video I/O utilities
│   │   ├── visualization.py     # Visualization utilities
│   │   └── annotation_utils.py  # Annotation export
│   └── models/
│       └── __init__.py
├── configs/
│   └── config.yaml              # Main configuration file
├── examples/
│   ├── detect_image.py          # Image detection example
│   ├── detect_video.py          # Video detection example
│   └── detect_camera.py         # Real-time camera example
├── data/
│   ├── models/                  # Pre-trained model weights
│   └── datasets/                # Training/test datasets
├── output/
│   └── detections/              # Output detection results
├── tests/
│   └── test_detectors.py        # Unit tests
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ParkingLotDetection
```

### 2. Create Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Pre-trained Models

The system uses YOLOv8 models which will be automatically downloaded on first use. You can also manually download from:
- [YOLOv8 Models](https://github.com/ultralytics/ultralytics)

## Quick Start

### Image Detection

```python
from src.pipeline import ParkingLotDetectionPipeline

# Initialize pipeline
pipeline = ParkingLotDetectionPipeline(device="cuda")

# Detect in image
results = pipeline.detect_image("parking_lot.jpg", save_output=True)

print(f"Vehicles: {results['vehicles']['count']}")
print(f"Occupied spaces: {results['parking_spaces']['occupancy']['occupied']}")
```

Or use the example script:

```bash
python examples/detect_image.py
```

### Video Detection

```bash
python examples/detect_video.py
```

### Real-time Camera Detection

```bash
python examples/detect_camera.py
```

Press 'q' to exit.

## Configuration

Edit `configs/config.yaml` to customize:

- **Model paths**: Change YOLO model versions (nano, small, medium, large)
- **Confidence thresholds**: Adjust detection sensitivity
- **Device**: Use CUDA GPU or CPU inference
- **Output format**: Choose JSON, YOLO, or XML annotations
- **Display options**: Show detections, confidence scores, parking status

### Key Configuration Options

```yaml
model:
  vehicle_detector: "yolov8n.pt"           # Vehicle model (n/s/m/l/x)
  parking_detector: "yolov8n.pt"           # Parking space model
  confidence_threshold: 0.5                # Detection confidence

detection:
  min_vehicle_confidence: 0.5
  min_space_confidence: 0.5
  nms_iou_threshold: 0.45

performance:
  device: "cuda"                           # cuda or cpu
  half_precision: false                    # FP16 for faster inference
```

## API Reference

### ParkingLotDetectionPipeline

Main class for running detection:

```python
pipeline = ParkingLotDetectionPipeline(config_path=None, device="cuda")

# Image detection
results = pipeline.detect_image(image_path, save_output=True)

# Video detection
results = pipeline.detect_video(video_path, save_output=True, max_frames=None)

# Camera detection
results = pipeline.detect_camera(camera_id=0, duration=None)
```

### VehicleDetector

```python
from src.detectors import VehicleDetector

detector = VehicleDetector(model_path="yolov8n.pt", device="cuda")
detections = detector.detect(image, confidence=0.5)
count = detector.get_vehicle_count(detections)
```

### ParkingDetector

```python
from src.detectors import ParkingDetector

detector = ParkingDetector(model_path="yolov8n.pt", device="cuda")
detections = detector.detect(image, confidence=0.5)
stats = detector.get_occupancy_status(detections)
# Returns: {'occupied': ..., 'empty': ..., 'total': ..., 'occupancy_rate': ...}
```

## Output Format

### Detection Results Dictionary

```python
{
    'vehicles': {
        'count': 5,
        'detections': [
            {
                'bbox': [x1, y1, x2, y2],
                'class': 'car',
                'confidence': 0.95,
                'class_id': 2,
                'area': 12345
            },
            ...
        ]
    },
    'parking_spaces': {
        'detections': [...],
        'occupancy': {
            'occupied': 15,
            'empty': 25,
            'total': 40,
            'occupancy_rate': 37.5
        }
    }
}
```

## Performance Tips

1. **Use GPU**: Set `device: "cuda"` in config for ~10x speedup
2. **Smaller Models**: Use "yolov8n.pt" (nano) for faster inference
3. **Frame Skipping**: Set `frame_skip: 2` to process every other frame
4. **Batch Processing**: Process multiple images together
5. **Half Precision**: Enable `half_precision: true` for faster GPU inference

## Training Custom Models

To train on your own parking lot dataset:

```bash
yolo detect train data=parking_lot_dataset.yaml model=yolov8n.pt epochs=100
```

## Supported Input Formats

- **Images**: JPG, PNG, BMP, WEBP, TIFF
- **Videos**: MP4, AVI, MOV, MKV, FLV
- **Camera**: Built-in/USB webcams

## Troubleshooting

### CUDA Out of Memory
- Use smaller model: "yolov8n.pt" instead of "yolov8l.pt"
- Reduce `batch_size` in config
- Enable `half_precision: true`

### Slow Performance
- Switch to GPU: `device: "cuda"`
- Use smaller model
- Skip frames: `frame_skip: 2`

### Detection Quality Issues
- Adjust `confidence_threshold` in config
- Use larger model if sufficient VRAM
- Check lighting conditions in images/video

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{parking_lot_detection_2024,
  author = {Your Name},
  title = {Parking Lot and Vehicle Detection System},
  year = {2024},
  url = {https://github.com/yourusername/ParkingLotDetection}
}
```

## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) for the detection models
- [OpenCV](https://opencv.org/) for image processing
- [PyTorch](https://pytorch.org/) for deep learning framework

## Contact

For questions or suggestions, please open an issue on GitHub or contact the project maintainer.

---

**Last Updated**: 2024  
**Version**: 1.0.0
