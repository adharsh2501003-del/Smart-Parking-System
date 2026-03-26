"""Tests for the parking lot detection system"""

import unittest
from pathlib import Path


class TestVehicleDetector(unittest.TestCase):
    """Test vehicle detector"""
    
    def setUp(self):
        """Set up test fixtures"""
        from src.detectors import VehicleDetector
        self.detector = VehicleDetector(device="cpu")
    
    def test_detector_initialization(self):
        """Test detector can be initialized"""
        self.assertIsNotNone(self.detector.model)


class TestParkingDetector(unittest.TestCase):
    """Test parking detector"""
    
    def setUp(self):
        """Set up test fixtures"""
        from src.detectors import ParkingDetector
        self.detector = ParkingDetector(device="cpu")
    
    def test_detector_initialization(self):
        """Test detector can be initialized"""
        self.assertIsNotNone(self.detector.model)
    
    def test_occupancy_status(self):
        """Test occupancy status calculation"""
        detections = [
            {'is_occupied': True},
            {'is_occupied': False},
            {'is_occupied': True}
        ]
        
        status = self.detector.get_occupancy_status(detections)
        
        self.assertEqual(status['occupied'], 2)
        self.assertEqual(status['empty'], 1)
        self.assertEqual(status['total'], 3)


class TestConfigLoader(unittest.TestCase):
    """Test configuration loader"""
    
    def test_config_loading(self):
        """Test config file can be loaded"""
        from src.utils import load_config
        config = load_config()
        
        self.assertIsNotNone(config)
        self.assertIn('model', config)
        self.assertIn('detection', config)


if __name__ == '__main__':
    unittest.main()
