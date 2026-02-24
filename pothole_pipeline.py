"""
Pothole Detection and Dimensioning System
Using Camera Calibration, IMU Sensor Fusion, and AI Detection
"""

import cv2
import numpy as np
import json
import time
import os
from datetime import datetime, timedelta
from pathlib import Path
import pickle

# For IMU data (if using phone sensors via CSV or connected device)
import pandas as pd
# from scipy.integrate import cumtrapz

# For AI detection (YOLO)
import torch
from ultralytics import YOLO

# For GPS processing
import gpxpy
import gpxpy.gpx

# ============================================================================
# PHASE 1: CAMERA CALIBRATION MODULE
# ============================================================================

class CameraCalibrator:
    """
    Chessboard camera calibration to get intrinsic parameters and distortion coefficients
    """
    
    def __init__(self, chessboard_size=(9, 6), square_size=0.025):  # 25mm squares
        """
        Initialize calibrator with chessboard specifications
        Args:
            chessboard_size: Number of inner corners (width, height)
            square_size: Size of each square in meters
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Prepare object points (0,0,0), (1,0,0), ... in real-world coordinates
        self.object_points = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.object_points[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.object_points *= square_size  # Scale to real size
        
        # Storage for calibration data
        self.object_points_list = []  # 3D points in real world
        self.image_points_list = []   # 2D points in image plane
        self.image_shape = None
        
        # Calibration results
        self.camera_matrix = None      # Intrinsic matrix K
        self.dist_coeffs = None        # Distortion coefficients
        self.rvecs = None              # Rotation vectors
        self.tvecs = None              # Translation vectors
        
    def find_chessboard_corners(self, image):
        """
        Find chessboard corners in a single image
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)
        
        if ret:
            # Refine corner positions
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
            return True, corners_refined
        return False, None
    
    def add_calibration_image(self, image):
        """
        Process and add a calibration image
        """
        if self.image_shape is None:
            self.image_shape = image.shape[:2][::-1]  # (width, height)
        
        ret, corners = self.find_chessboard_corners(image)
        
        if ret:
            self.object_points_list.append(self.object_points)
            self.image_points_list.append(corners)
            print(f"✓ Added calibration image. Total: {len(self.image_points_list)}")
            return True
        else:
            print("✗ No chessboard found in image")
            return False
    
    def calibrate(self):
        """
        Perform camera calibration using collected images
        """
        if len(self.image_points_list) < 10:
            print("Warning: At least 10 images recommended for good calibration")
        
        ret, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
            self.object_points_list,
            self.image_points_list,
            self.image_shape,
            None, None
        )
        
        if ret:
            print("\n=== Calibration Successful ===")
            print(f"Camera Matrix (Intrinsic Parameters K):")
            print(self.camera_matrix)
            print(f"\nDistortion Coefficients:")
            print(self.dist_coeffs.ravel())
            print(f"\nReprojection Error: {ret:.6f}")
            
            # Calculate and print focal length in pixels
            fx = self.camera_matrix[0, 0]
            fy = self.camera_matrix[1, 1]
            print(f"\nFocal Length (pixels): fx={fx:.2f}, fy={fy:.2f}")
            
            return True
        else:
            print("Calibration failed")
            return False
    
    def save_calibration(self, filepath="camera_calibration.pkl"):
        """
        Save calibration results to file
        """
        calibration_data = {
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs,
            'rvecs': self.rvecs,
            'tvecs': self.tvecs,
            'image_shape': self.image_shape,
            'chessboard_size': self.chessboard_size,
            'square_size': self.square_size
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(calibration_data, f)
        print(f"Calibration saved to {filepath}")
    
    def load_calibration(self, filepath="camera_calibration.pkl"):
        """
        Load calibration results from file
        """
        with open(filepath, 'rb') as f:
            calibration_data = pickle.load(f)
        
        self.camera_matrix = calibration_data['camera_matrix']
        self.dist_coeffs = calibration_data['dist_coeffs']
        self.rvecs = calibration_data['rvecs']
        self.tvecs = calibration_data['tvecs']
        self.image_shape = calibration_data['image_shape']
        
        print("Calibration loaded successfully")
        return True


# ============================================================================
# PHASE 2: IMU DATA PROCESSING MODULE
# ============================================================================
class IMUProcessor:
    """
    Process accelerometer and gyroscope data for height tracking
    Fixed version that handles datetime timestamps correctly
    """
    
    def __init__(self, initial_height=1.2, sampling_rate=100):  # 100 Hz typical for IMU
        """
        Initialize IMU processor
        Args:
            initial_height: Starting camera height in meters
            sampling_rate: IMU sampling rate in Hz
        """
        self.initial_height = initial_height
        self.current_height = initial_height
        self.sampling_rate = sampling_rate
        self.dt = 1.0 / sampling_rate
        
        # Sensor data storage
        self.raw_timestamps = []  # Store original timestamps (datetime objects)
        self.timestamps_seconds = []  # Store seconds since start for calculations
        self.accelerations = []  # Raw acceleration (including gravity)
        self.gyro_data = []      # Angular velocity
        
        # State variables
        self.velocity = 0.0
        self.height_history = [(0, initial_height)]
        self.orientation = {'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0}
        
        # Filters
        self.gravity = 9.81  # m/s²
        self.alpha = 0.8      # Low-pass filter coefficient
        
        # Reference time
        self.start_time = None
        
    def remove_gravity(self, accel, orientation):
        """
        Remove gravity component from accelerometer readings
        Uses orientation to project gravity vector
        """
        # Gravity vector in world coordinates
        g_world = np.array([0, 0, self.gravity])
        
        # Convert orientation to rotation matrix
        pitch = orientation['pitch']
        roll = orientation['roll']
        
        # Rotation matrices
        Rx = np.array([[1, 0, 0],[0, np.cos(roll), -np.sin(roll)],[0, np.sin(roll), np.cos(roll)]])
        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],[0, 1, 0],[-np.sin(pitch), 0, np.cos(pitch)]])
        
        R = Ry @ Rx
        
        # Gravity in sensor frame
        g_sensor = R.T @ g_world
        
        # Remove gravity from acceleration
        linear_accel = accel - g_sensor
        return linear_accel
    
    def low_pass_filter(self, data, previous):
        """
        Simple low-pass filter to reduce noise
        """
        return self.alpha * data + (1 - self.alpha) * previous
    
    def add_imu_sample(self, timestamp, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z):
        """
        Add a single IMU sample
        
        Args:
            timestamp: datetime object or float (seconds since epoch)
            accel_x, accel_y, accel_z: Acceleration in m/s²
            gyro_x, gyro_y, gyro_z: Angular velocity in rad/s
        """
        # Store raw timestamp
        self.raw_timestamps.append(timestamp)
        
        # Convert to seconds since start for calculations
        if self.start_time is None:
            self.start_time = timestamp
            self.timestamps_seconds.append(0.0)
        else:
            # Calculate seconds difference
            if hasattr(timestamp, 'timestamp'):  # datetime object
                seconds = (timestamp - self.start_time).total_seconds()
            else:  # numeric timestamp
                seconds = timestamp - self.start_time
            self.timestamps_seconds.append(seconds)
        
        # Store sensor data
        self.accelerations.append([float(accel_x), float(accel_y), float(accel_z)])
        self.gyro_data.append([float(gyro_x), float(gyro_y), float(gyro_z)])
    
    def process_imu_sequence(self):
        """
        Process all IMU data to track height changes
        """
        if len(self.accelerations) < 2:
            print("⚠️ Not enough IMU samples to process")
            return
        
        print(f"Processing {len(self.accelerations)} IMU samples...")
        
        # Convert to numpy arrays
        accel_array = np.array(self.accelerations)
        gyro_array = np.array(self.gyro_data)
        
        # Calculate time differences in seconds
        if len(self.timestamps_seconds) >= 2:
            time_diffs = np.diff(self.timestamps_seconds)
            # Handle any zero or negative time differences
            time_diffs = np.maximum(time_diffs, 0.001)  # minimum 1ms
        else:
            # Fallback to uniform sampling
            print("⚠️ Using uniform sampling rate")
            time_diffs = np.ones(len(accel_array)-1) * self.dt
        
        # Initialize arrays
        heights = [self.initial_height]
        velocities = [0.0]
        
        current_velocity = 0.0
        current_height = self.initial_height
        current_orientation = {'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0}
        
        for i in range(1, len(accel_array)):
            dt = time_diffs[i-1] if i-1 < len(time_diffs) else self.dt
            
            # Update orientation using gyroscope
            current_orientation['pitch'] += gyro_array[i, 0] * dt
            current_orientation['roll'] += gyro_array[i, 1] * dt
            current_orientation['yaw'] += gyro_array[i, 2] * dt
            
            # Remove gravity from acceleration
            linear_accel = self.remove_gravity(accel_array[i], current_orientation)
            
            # Update velocity (integration)
            current_velocity += linear_accel[2] * dt  # Z-axis acceleration
            
            # Apply low-pass filter to velocity
            current_velocity = self.low_pass_filter(current_velocity, velocities[-1])
            
            # Update height (integration)
            current_height += current_velocity * dt
            
            # Store results
            velocities.append(current_velocity)
            heights.append(current_height)
        
        # Store height history with timestamps in seconds
        self.height_history = list(zip(self.timestamps_seconds, heights))
        self.velocity = current_velocity
        self.current_height = current_height
        self.orientation = current_orientation
        
        print(f"✅ Height tracked: {self.initial_height:.2f}m → {self.current_height:.2f}m")
        print(f"   Height range: {min(heights):.3f} - {max(heights):.3f}m")
        print(f"   Duration: {self.timestamps_seconds[-1]:.2f}s")
        
    def get_height_at_time(self, timestamp):
        """
        Get interpolated height at specific timestamp
        
        Args:
            timestamp: datetime object or float seconds
        """
        if not self.height_history:
            return self.initial_height
        
        # Convert timestamp to seconds if it's datetime
        if hasattr(timestamp, 'timestamp') and self.start_time is not None:
            query_time = (timestamp - self.start_time).total_seconds()
        else:
            query_time = float(timestamp)
        
        timestamps = [t for t, _ in self.height_history]
        heights = [h for _, h in self.height_history]
        
        # Interpolate
        try:
            return float(np.interp(query_time, timestamps, heights))
        except:
            # If interpolation fails, return nearest
            idx = np.argmin(np.abs(np.array(timestamps) - query_time))
            return heights[idx]
    
    def get_orientation_at_time(self, timestamp):
        """
        Get orientation at specific timestamp
        Simplified - returns most recent orientation
        """
        return self.orientation
    
    def reset(self):
        """
        Reset IMU processor for new session
        """
        self.current_height = self.initial_height
        self.velocity = 0.0
        self.orientation = {'pitch': 0.0, 'roll': 0.0, 'yaw': 0.0}
        self.raw_timestamps = []
        self.timestamps_seconds = []
        self.accelerations = []
        self.gyro_data = []
        self.height_history = [(0, self.initial_height)]
        self.start_time = None
        
    def get_stats(self):
        """
        Get statistics about the IMU data
        """
        if len(self.accelerations) == 0:
            return "No data"
        
        if len(self.timestamps_seconds) > 0:
            duration = self.timestamps_seconds[-1]
            avg_rate = len(self.accelerations) / duration if duration > 0 else 0
        else:
            duration = 0
            avg_rate = 0
        
        heights = [h for _, h in self.height_history]
        
        stats = {
            'num_samples': len(self.accelerations),
            'duration_seconds': duration,
            'avg_sampling_rate': avg_rate,
            'height_min': min(heights) if heights else 0,
            'height_max': max(heights) if heights else 0,
            'height_range': max(heights) - min(heights) if heights else 0
        }
        
        return stats

# ============================================================================
# PHASE 3: IMAGE UNDISTORTION MODULE
# ============================================================================

class ImageUndistorter:
    """
    Apply camera calibration to undistort images
    """
    
    def __init__(self, camera_matrix, dist_coeffs):
        """
        Initialize with calibration data
        """
        self.camera_matrix = camera_matrix
        self.dist_coeffs = dist_coeffs
        self.map1 = None
        self.map2 = None
        self.new_camera_matrix = None
        self.roi = None
        
    def initialize_maps(self, image_shape):
        """
        Precompute undistortion maps for efficiency
        """
        h, w = image_shape[:2]
        
        # Get optimal new camera matrix
        self.new_camera_matrix, self.roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
        )
        
        # Precompute maps
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.camera_matrix, self.dist_coeffs, None,
            self.new_camera_matrix, (w, h), cv2.CV_32FC1
        )
        
    def undistort_image(self, image):
        """
        Apply undistortion to a single image
        """
        if self.map1 is None or image.shape[:2][::-1] != (self.map1.shape[1], self.map1.shape[0]):
            self.initialize_maps(image.shape)
        
        # Apply undistortion
        undistorted = cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR)
        
        # Crop to valid region (optional)
        x, y, w, h = self.roi
        undistorted = undistorted[y:y+h, x:x+w]
        
        return undistorted


# ============================================================================
# PHASE 4: AI DETECTION MODULE (YOLO)
# ============================================================================

class PotholeDetector:
    """
    YOLO-based pothole detection
    """
    
    def __init__(self, model_path="model/road_defects_detection_model.pt", conf_threshold=0.5):
        """
        Initialize YOLO model
        If using custom-trained model, provide path to weights
        """
        self.conf_threshold = conf_threshold
        self.model = YOLO(model_path)
        
        self.pothole_class_id = 0
        
    def detect(self, image):
        """
        Detect potholes in image
        Returns list of detections with bounding boxes
        """
        # Run inference
        results = self.model(image, conf=self.conf_threshold)[0]
        
        detections = []
        
        # Process results
        for box in results.boxes:
            # Get class ID and confidence
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            # Filter for pothole class (if using custom model)
            # if class_id != self.pothole_class_id:
            #     continue
            
            # Get bounding box coordinates (pixel coordinates)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            
            detections.append({
                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                'confidence': confidence,
                'class_id': class_id
            })
        
        return detections
    
    def draw_detections(self, image, detections):
        """
        Draw bounding boxes on image for visualization
        """
        result_image = image.copy()
        
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['confidence']
            
            # Draw rectangle
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Add label
            label = f"Pothole: {conf:.2f}"
            cv2.putText(result_image, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result_image


#         return result_image
# ============================================================================
# PHASE 5: HOMOGRAPHY & DIMENSIONING MODULE
# ============================================================================

class DimensionCalculator:
    """
    Convert pixel coordinates to real-world dimensions using homography
    """
    
    def __init__(self, camera_matrix, initial_height=1.2):
        """
        Initialize dimension calculator
        Args:
            camera_matrix: Intrinsic matrix K from calibration
            initial_height: Initial camera height in meters
        """
        self.K = camera_matrix
        self.fx = camera_matrix[0, 0]  # Focal length in pixels
        self.fy = camera_matrix[1, 1]
        self.cx = camera_matrix[0, 2]  # Principal point
        self.cy = camera_matrix[1, 2]
        
        self.initial_height = initial_height
        self.current_height = initial_height
        
        # Last computed homography
        self.H = None
        
    def update_height(self, new_height):
        """
        Update current camera height (from IMU tracking)
        """
        self.current_height = new_height
        
    def compute_homography(self, pitch_angle, roll_angle):
        """
        Compute homography matrix H = K · [r1 r2 t]
        
        Args:
            pitch_angle: Rotation around X-axis (radians)
            roll_angle: Rotation around Y-axis (radians)
        
        Returns:
            3x3 homography matrix
        """
        # Rotation matrix from pitch and roll
        # Assuming camera looking down at road
        Rx = np.array([[1, 0, 0],[0, np.cos(roll_angle), -np.sin(roll_angle)],[0, np.sin(roll_angle), np.cos(roll_angle)]])
        
        Ry = np.array([[np.cos(pitch_angle), 0, np.sin(pitch_angle)],[0, 1, 0],[-np.sin(pitch_angle), 0, np.cos(pitch_angle)]])
        
        R = Ry @ Rx  # Combined rotation
        
        # First two columns of rotation matrix
        r1 = R[:, 0]
        r2 = R[:, 1]
        
        t = np.array([0, -self.current_height, 0]).reshape(3, 1)
        
        # Construct [r1 r2 t] matrix (3x3)
        RT = np.hstack([r1.reshape(3, 1), r2.reshape(3, 1), t])
        
        # Compute homography
        self.H = self.K @ RT
        
        return self.H
    
    def pixel_to_world(self, u, v):
        """
        Convert pixel coordinates to world coordinates using homography
        
        Args:
            u, v: Pixel coordinates
            
        Returns:
            (X, Y) coordinates in meters on ground plane
        """
        if self.H is None:
            raise ValueError("Homography not computed. Call compute_homography first.")
        
        # Convert to homogeneous coordinates
        pixel_point = np.array([u, v, 1.0])
        
        # Apply homography
        world_point = self.H @ pixel_point
        
        # Convert back from homogeneous
        world_point = world_point / world_point[2]
        
        return world_point[0], world_point[1]
    
    def compute_scale_factor(self):
        """
        Compute current scale factor (cm per pixel)
        Scale = height / focal length (simplified for ground plane)
        """
        # Convert height to cm
        height_cm = self.current_height * 100
        
        # Scale factor: cm per pixel
        scale = height_cm / self.fx
        
        return scale
    
    def bbox_to_dimensions(self, bbox, pitch, roll, method='homography'):
        """
        Convert bounding box to real-world dimensions
        
        Args:
            bbox: [x1, y1, x2, y2] in pixel coordinates
            pitch, roll: Camera orientation in radians
            method: 'homography' or 'scale_factor'
            
        Returns:
            Dictionary with width, height, area in meters
        """
        x1, y1, x2, y2 = bbox
        
        if method == 'homography':
            # Method 1: Using full homography projection
            self.compute_homography(pitch, roll)
            
            # Project all four corners to world coordinates
            corners = [
                (x1, y1), (x2, y1),  # Top-left, top-right
                (x2, y2), (x1, y2)    # Bottom-right, bottom-left
            ]
            
            world_corners = []
            for u, v in corners:
                X, Y = self.pixel_to_world(u, v)
                world_corners.append((X, Y))
            
            # Calculate width and length from projected corners
            # Width = distance between top-left and top-right
            width = np.sqrt((world_corners[1][0] - world_corners[0][0])**2 +
                           (world_corners[1][1] - world_corners[0][1])**2)
            
            # Length = distance between top-left and bottom-left
            length = np.sqrt((world_corners[3][0] - world_corners[0][0])**2 +
                            (world_corners[3][1] - world_corners[0][1])**2)
            
        else:
            # Method 2: Simplified scale factor method
            scale = self.compute_scale_factor() / 100  # Convert cm/m to m/pixel
            
            # Get pixel dimensions
            pixel_width = x2 - x1
            pixel_height = y2 - y1
            
            # Convert to meters using scale factor
            width = pixel_width * scale
            length = pixel_height * scale
        
        # Calculate area
        area = width * length
        
        return {
            'width_m': width,
            'length_m': length,
            'area_m2': area,
            'method': method,
            'height_at_capture': self.current_height
        }


# ============================================================================
# PHASE 6: GPS MAPPING MODULE
# ============================================================================

class GPSMapper:
    """
    Handle GPS coordinates and mapping output
    """
    
    def __init__(self):
        self.locations = []
        self.gpx = gpxpy.gpx.GPX()
        
        # Create track
        self.gpx_track = gpxpy.gpx.GPXTrack()
        self.gpx.tracks.append(self.gpx_track)
        
        # Create segment
        self.gpx_segment = gpxpy.gpx.GPXTrackSegment()
        self.gpx_track.segments.append(self.gpx_segment)
        
    def add_location(self, latitude, longitude, timestamp, metadata=None):
        """
        Add a GPS location point
        """
        point = {
            'lat': latitude,
            'lon': longitude,
            'time': timestamp,
            'metadata': metadata or {}
        }
        self.locations.append(point)
        
        # Add to GPX track
        gpx_point = gpxpy.gpx.GPXTrackPoint(
            latitude=latitude,
            longitude=longitude,
            time=datetime.fromtimestamp(timestamp)
        )
        self.gpx_segment.points.append(gpx_point)
        
    def save_gpx(self, filepath="track.gpx"):
        """
        Save track to GPX file
        """
        with open(filepath, 'w') as f:
            f.write(self.gpx.to_xml())
        print(f"GPX track saved to {filepath}")
        
    def create_geojson_feature(self, pothole_data):
        """
        Create a GeoJSON feature for a pothole detection
        """
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [pothole_data['longitude'], pothole_data['latitude']]
            },
            "properties": {
                "width_m": pothole_data['width_m'],
                "length_m": pothole_data['length_m'],
                "area_m2": pothole_data['area_m2'],
                "severity": pothole_data.get('severity', 'Unknown'),
                "timestamp": pothole_data['timestamp'],
                "image_file": pothole_data.get('image_file', ''),
                "confidence": pothole_data.get('confidence', 0)
            }
        }
        return feature
    
    def save_geojson(self, pothole_detections, filepath="potholes.geojson"):
        """
        Save all detections as GeoJSON
        """
        geojson = {
            "type": "FeatureCollection",
            "features": []
        }
        
        for detection in pothole_detections:
            feature = self.create_geojson_feature(detection)
            geojson["features"].append(feature)
        
        with open(filepath, 'w') as f:
            json.dump(geojson, f, indent=2)
        print(f"GeoJSON saved to {filepath}")


# ============================================================================
# PHASE 7: MAIN PIPELINE INTEGRATION
# ============================================================================

class PotholeMappingPipeline:
    """
    Main pipeline integrating all modules
    """
    
    def __init__(self, calibration_file="camera_calibration.pkl", 
                 yolo_model="model/road_defects_detection_model.pt",
                 initial_height=1.2):
        """
        Initialize the complete pipeline
        """
        print("=" * 60)
        print("POTHOLE MAPPING PIPELINE INITIALIZATION")
        print("=" * 60)
        
        # Step 1: Load camera calibration
        print("\n[1/6] Loading camera calibration...")
        self.calibrator = CameraCalibrator()
        self.calibrator.load_calibration(calibration_file)
        
        # Step 2: Initialize undistorter
        print("[2/6] Initializing image undistorter...")
        self.undistorter = ImageUndistorter(
            self.calibrator.camera_matrix,
            self.calibrator.dist_coeffs
        )
        
        # Step 3: Initialize IMU processor
        print("[3/6] Initializing IMU processor...")
        self.imu = IMUProcessor(initial_height=initial_height)
        
        # Step 4: Initialize pothole detector
        print("[4/6] Loading YOLO model...")
        self.detector = PotholeDetector(model_path=yolo_model)
        
        # Step 5: Initialize dimension calculator
        print("[5/6] Initializing dimension calculator...")
        self.dimension_calc = DimensionCalculator(
            self.calibrator.camera_matrix,
            initial_height=initial_height
        )
        
        # Step 6: Initialize GPS mapper
        print("[6/6] Initializing GPS mapper...")
        self.gps = GPSMapper()
        
        # Storage for results
        self.detections_log = []
        self.processed_images = []
        
        print("\n✓ Pipeline ready for processing")
        print("=" * 60)
        
    def load_sensor_data(self, imu_csv_file, gps_csv_file=None):
        """
        Load synchronized IMU and GPS data from CSV files
        Fixed to handle datetime timestamps properly
        """
        print(f"\nLoading sensor data...")
        
        # Load IMU data
        if imu_csv_file and os.path.exists(imu_csv_file):
            print(f"  Reading IMU data from: {imu_csv_file}")
            imu_df = pd.read_csv(imu_csv_file)
            
            print(f"  IMU columns: {list(imu_df.columns)}")
            
            # Check if timestamp column exists
            if 'timestamp' not in imu_df.columns:
                print("  ⚠️ No timestamp column found, creating synthetic timestamps")
                # Create synthetic timestamps
                start_time = datetime.now()
                imu_df['timestamp'] = [start_time + timedelta(seconds=i*0.01) for i in range(len(imu_df))]
            
            # Process each row
            sample_count = 0
            for idx, row in imu_df.iterrows():
                try:
                    # Parse timestamp
                    timestamp = row['timestamp']
                    if isinstance(timestamp, str):
                        try:
                            timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                        except:
                            # Try common formats
                            for fmt in ['%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S.%f']:
                                try:
                                    timestamp = datetime.strptime(timestamp, fmt)
                                    break
                                except:
                                    continue
                    
                    # Get acceleration values (handle different column names)
                    accel_x = row.get('accel_x', row.get('ax', row.get('AccelX', 0)))
                    accel_y = row.get('accel_y', row.get('ay', row.get('AccelY', 0)))
                    accel_z = row.get('accel_z', row.get('az', row.get('AccelZ', 9.81)))
                    
                    # Get gyroscope values
                    gyro_x = row.get('gyro_x', row.get('gx', row.get('GyroX', 0)))
                    gyro_y = row.get('gyro_y', row.get('gy', row.get('GyroY', 0)))
                    gyro_z = row.get('gyro_z', row.get('gz', row.get('GyroZ', 0)))
                    
                    # Add to IMU processor
                    self.imu.add_imu_sample(
                        timestamp,
                        float(accel_x), float(accel_y), float(accel_z),
                        float(gyro_x), float(gyro_y), float(gyro_z)
                    )
                    sample_count += 1
                    
                except Exception as e:
                    print(f"  ⚠️ Error processing row {idx}: {e}")
                    continue
            
            # Process the IMU sequence
            if sample_count > 0:
                self.imu.process_imu_sequence()
                stats = self.imu.get_stats()
                print(f"  ✅ Loaded {sample_count} IMU samples")
                if isinstance(stats, dict):
                    print(f"     Duration: {stats['duration_seconds']:.1f}s")
                    print(f"     Height range: {stats['height_min']:.3f} - {stats['height_max']:.3f}m")
        else:
            print(f"  ⚠️ IMU file not found: {imu_csv_file}")
        
        # Load GPS data
        if gps_csv_file and os.path.exists(gps_csv_file):
            print(f"\n  Reading GPS data from: {gps_csv_file}")
            gps_df = pd.read_csv(gps_csv_file)
            
            for idx, row in gps_df.iterrows():
                try:
                    timestamp = row['timestamp']
                    if isinstance(timestamp, str):
                        timestamp = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
                    
                    self.gps.add_location(
                        float(row.get('latitude', row.get('lat', 0))),
                        float(row.get('longitude', row.get('lon', 0))),
                        timestamp
                    )
                except Exception as e:
                    continue
            
            print(f"  ✅ Loaded {len(gps_df)} GPS points")



    def process_image(self, image_path, timestamp=None):
        """
        Process a single image through the complete pipeline
        """
        print(f"\nProcessing: {os.path.basename(image_path)}")
        
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            print(f"✗ Failed to read image: {image_path}")
            return None
        
        # Use current time if timestamp not provided
        if timestamp is None:
            timestamp = time.time()
        
        # STEP 1: Undistort image
        print("  Step 1: Undistorting image...")
        undistorted = self.undistorter.undistort_image(image)
        
        # STEP 2: Get current camera height and orientation from IMU
        print("  Step 2: Getting sensor data...")
        current_height = self.imu.get_height_at_time(timestamp)
        orientation = self.imu.get_orientation_at_time(timestamp)
        
        pitch = orientation['pitch']
        roll = orientation['roll']
        
        print(f"    Height: {current_height:.3f}m, Pitch: {np.degrees(pitch):.1f}°, Roll: {np.degrees(roll):.1f}°")
        
        # Update dimension calculator with current height
        self.dimension_calc.update_height(current_height)
        
        # STEP 3: Detect potholes
        print("  Step 3: Running AI detection...")
        detections = self.detector.detect(undistorted)
        print(f"    Found {len(detections)} potential potholes")
        
        # STEP 4: Calculate dimensions for each detection
        print("  Step 4: Computing real-world dimensions...")
        
        image_results = []
        for i, det in enumerate(detections):
            bbox = det['bbox']
            
            # Get dimensions using homography method
            dimensions = self.dimension_calc.bbox_to_dimensions(
                bbox, pitch, roll, method='homography'
            )
            
            # Determine severity based on area
            area = dimensions['area_m2']
            if area < 0.1:
                severity = "Low"
            elif area < 0.5:
                severity = "Medium"
            else:
                severity = "High"
            
            # Get GPS coordinates (interpolated from track)
            # In practice, you'd find nearest GPS point to timestamp
            gps_point = None
            if self.gps.locations:
                # Simplified: use first GPS point (improve with interpolation)
                gps_point = self.gps.locations[0]
                lat = gps_point['lat']
                lon = gps_point['lon']
            else:
                lat = lon = 0.0
            
            # Create detection record
            detection_record = {
                'image_file': os.path.basename(image_path),
                'timestamp': timestamp,
                'latitude': lat,
                'longitude': lon,
                'width_m': dimensions['width_m'],
                'length_m': dimensions['length_m'],
                'area_m2': dimensions['area_m2'],
                'severity': severity,
                'confidence': det['confidence'],
                'height_at_capture': current_height,
                'pitch_deg': np.degrees(pitch),
                'roll_deg': np.degrees(roll),
                'bbox_pixels': bbox
            }
            
            image_results.append(detection_record)
            self.detections_log.append(detection_record)
            
            print(f"    Pothole {i+1}: {dimensions['width_m']:.3f}m x {dimensions['length_m']:.3f}m, Area: {dimensions['area_m2']:.3f}m², Severity: {severity}")
        
        # STEP 5: Save annotated image
        if detections:
            annotated = self.detector.draw_detections(undistorted, detections)
            
            # Add dimension info to image
            for i, det in enumerate(image_results):
                y_offset = 30 + i * 60
                info_text = f"P{i+1}: {det['width_m']:.2f}m x {det['length_m']:.2f}m, Area: {det['area_m2']:.2f}m²"
                cv2.putText(annotated, info_text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
            
            # Save annotated image
            output_dir = "output/annotated"
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"annotated_{os.path.basename(image_path)}")
            cv2.imwrite(output_path, annotated)
            print(f"  Step 5: Annotated image saved to {output_path}")
        
        return image_results
    
    def process_video(self, video_path, output_video_path=None):
        """
        Process video frame by frame
        """
        print(f"\nProcessing video: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Initialize video writer
        if output_video_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        frame_count = 0
        frame_results = []
        
        # Initialize undistortion maps for video size
        self.undistorter.initialize_maps((height, width))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Calculate timestamp based on frame number
            timestamp = frame_count / fps
            
            # Process frame
            result = self.process_frame(frame, timestamp)
            
            if result and output_video_path:
                out.write(result['annotated_frame'])
            
            frame_count += 1
            if frame_count % 30 == 0:
                print(f"  Processed {frame_count} frames")
        
        cap.release()
        if output_video_path:
            out.release()
        
        print(f"Video processing complete. {frame_count} frames processed.")
    
    def process_frame(self, frame, timestamp):
        """
        Process a single video frame
        """
        # Undistort
        undistorted = self.undistorter.undistort_image(frame)
        
        # Get sensor data
        current_height = self.imu.get_height_at_time(timestamp)
        orientation = self.imu.get_orientation_at_time(timestamp)
        
        pitch = orientation['pitch']
        roll = orientation['roll']
        
        self.dimension_calc.update_height(current_height)
        
        # Detect potholes
        detections = self.detector.detect(undistorted)
        
        if not detections:
            return None
        
        # Calculate dimensions
        for det in detections:
            bbox = det['bbox']
            dimensions = self.dimension_calc.bbox_to_dimensions(
                bbox, pitch, roll, method='homography'
            )
            
            detection_record = {
                'timestamp': timestamp,
                'width_m': dimensions['width_m'],
                'length_m': dimensions['length_m'],
                'area_m2': dimensions['area_m2'],
                'confidence': det['confidence'],
                'bbox_pixels': bbox
            }
            
            self.detections_log.append(detection_record)
        
        # Draw annotations
        annotated = self.detector.draw_detections(undistorted, detections)
        
        return {
            'detections': detections,
            'dimensions': dimensions,
            'annotated_frame': annotated
        }
    
    def save_results(self, output_dir="output"):
        """
        Save all results to files
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save detections log as JSON
        log_file = os.path.join(output_dir, "pothole_detections.json")
        with open(log_file, 'w') as f:
            json.dump(self.detections_log, f, indent=2, default=str)
        print(f"\n✓ Detection log saved to {log_file}")
        
        # Save as GeoJSON for mapping
        if self.detections_log:
            geojson_file = os.path.join(output_dir, "potholes.geojson")
            self.gps.save_geojson(self.detections_log, geojson_file)
        
        # Generate summary statistics
        if self.detections_log:
            total_potholes = len(self.detections_log)
            total_area = sum(d['area_m2'] for d in self.detections_log)
            avg_area = total_area / total_potholes if total_potholes > 0 else 0
            
            severity_counts = {
                'Low': sum(1 for d in self.detections_log if d.get('severity') == 'Low'),
                'Medium': sum(1 for d in self.detections_log if d.get('severity') == 'Medium'),
                'High': sum(1 for d in self.detections_log if d.get('severity') == 'High')
            }
            
            summary = {
                'total_potholes': total_potholes,
                'total_area_sqm': total_area,
                'average_area_sqm': avg_area,
                'severity_distribution': severity_counts,
                'processing_date': str(datetime.now())
            }
            
            summary_file = os.path.join(output_dir, "summary.json")
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2)
            
            print("\n=== SUMMARY STATISTICS ===")
            print(f"Total potholes detected: {total_potholes}")
            print(f"Total area: {total_area:.2f} m²")
            print(f"Average area: {avg_area:.2f} m²")
            print(f"Severity: Low={severity_counts['Low']}, Medium={severity_counts['Medium']}, High={severity_counts['High']}")


# ============================================================================
# PHASE 8: CALIBRATION SCRIPT (Standalone)
# ============================================================================

def run_calibration():
    """
    Run camera calibration using chessboard images
    """
    print("\n=== CAMERA CALIBRATION ===\n")
    
    # Initialize calibrator
    calibrator = CameraCalibrator(chessboard_size=(9, 6), square_size=0.025)
    
    # Load calibration images
    image_dir = "calibration_images"
    if not os.path.exists(image_dir):
        print(f"Creating directory: {image_dir}")
        os.makedirs(image_dir)
        print("Please add chessboard images to 'calibration_images' folder and run again.")
        return
    
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    
    if len(image_files) < 10:
        print(f"Warning: Only {len(image_files)} images found. Need at least 10 for good calibration.")
    
    print(f"Found {len(image_files)} calibration images")
    
    # Process each image
    successful = 0
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        image = cv2.imread(img_path)
        
        if calibrator.add_calibration_image(image):
            successful += 1
            
        # Show result
        cv2.imshow('Calibration Image', image)
        cv2.waitKey(100)
    
    cv2.destroyAllWindows()
    
    if successful < 5:
        print(f"Only {successful} valid chessboard images. Need at least 5 for calibration.")
        return
    
    # Perform calibration
    if calibrator.calibrate():
        # Save results
        calibrator.save_calibration("camera_calibration.pkl")
        
        # Calculate calibration error
        mean_error = 0
        for i in range(len(calibrator.object_points_list)):
            img_points2, _ = cv2.projectPoints(
                calibrator.object_points_list[i],
                calibrator.rvecs[i],
                calibrator.tvecs[i],
                calibrator.camera_matrix,
                calibrator.dist_coeffs
            )
            error = cv2.norm(calibrator.image_points_list[i], img_points2, cv2.NORM_L2) / len(img_points2)
            mean_error += error
        
        print(f"\nMean reprojection error: {mean_error/len(calibrator.object_points_list):.4f} pixels")
        
        # Test undistortion on one image
        test_img = cv2.imread(os.path.join(image_dir, image_files[0]))
        undistorter = ImageUndistorter(calibrator.camera_matrix, calibrator.dist_coeffs)
        undistorted = undistorter.undistort_image(test_img)
        
        # Save comparison
        cv2.imwrite("output/original_calibration.jpg", test_img)
        cv2.imwrite("output/undistorted_calibration.jpg", undistorted)
        print("\nSaved original and undistorted images to output folder for comparison")
        
        # Print camera parameters in a clean format
        print("\n=== CAMERA PARAMETERS ===")
        K = calibrator.camera_matrix
        print(f"Focal Length (fx, fy): [{K[0,0]:.2f}, {K[1,1]:.2f}] pixels")
        print(f"Principal Point (cx, cy): [{K[0,2]:.2f}, {K[1,2]:.2f}] pixels")
        print(f"Distortion Coefficients (k1, k2, p1, p2, k3): {calibrator.dist_coeffs.ravel()}")
        
    else:
        print("Calibration failed")


# ============================================================================
# PHASE 9: MAIN EXECUTION SCRIPT
# ============================================================================

def main():
    """
    Main execution function
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Pothole Detection and Mapping Pipeline')
    parser.add_argument('--mode', type=str, choices=['calibrate', 'process', 'demo'], default='demo', help='Mode: calibrate camera, process images, or run demo')
    parser.add_argument('--input', type=str, help='Input image/video file or directory')
    parser.add_argument('--imu', type=str, help='IMU data CSV file')
    parser.add_argument('--gps', type=str, help='GPS data CSV file')
    parser.add_argument('--height', type=float, default=1.2, help='Initial camera height (m)')
    parser.add_argument('--calibration', type=str, default='camera_calibration.pkl',help='Calibration file path')
    
    args = parser.parse_args()
    
    if args.mode == 'calibrate':
        # Run calibration only
        run_calibration()
        
    elif args.mode == 'process':
        # Process images with existing calibration
        if not os.path.exists(args.calibration):
            print(f"Calibration file {args.calibration} not found. Run calibration first.")
            return
        
        # Initialize pipeline
        pipeline = PotholeMappingPipeline(
            calibration_file=args.calibration,
            initial_height=args.height
        )
        
        # Load sensor data if provided
        if args.imu:
            pipeline.load_sensor_data(args.imu, args.gps)
        
        # Process input
        if os.path.isfile(args.input):
            # Single image
            if args.input.lower().endswith(('.jpg', '.png', '.jpeg')):
                pipeline.process_image(args.input)
            # Video file
            elif args.input.lower().endswith(('.mp4', '.avi', '.mov')):
                output_video = f"output/processed_{os.path.basename(args.input)}"
                pipeline.process_video(args.input, output_video)
        elif os.path.isdir(args.input):
            # Directory of images
            image_files = [f for f in os.listdir(args.input)
                          if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            
            for img_file in image_files:
                img_path = os.path.join(args.input, img_file)
                pipeline.process_image(img_path)
        else:
            print(f"Input not found: {args.input}")
            return
        
        # Save results
        pipeline.save_results()
        
    elif args.mode == 'demo':
        # Run demo with synthetic data
        print("\n" + "="*60)
        print("POTHOLE DETECTION & MAPPING DEMO")
        print("="*60)
        
        # Check if calibration exists, if not create synthetic one
        if not os.path.exists("camera_calibration.pkl"):
            print("\nNo calibration found. Creating synthetic calibration for demo...")
            create_demo_calibration()
        
        # Initialize pipeline
        pipeline = PotholeMappingPipeline(
            calibration_file="camera_calibration.pkl",
            initial_height=1.2
        )
        
        # Create demo IMU data (simulated movement)
        print("\nGenerating synthetic IMU data...")
        create_demo_imu_data(pipeline.imu)
        
        # Create demo GPS track
        print("Generating synthetic GPS track...")
        create_demo_gps_data(pipeline.gps)
        
        # Create a demo image with a simulated pothole
        print("Generating synthetic pothole image...")
        demo_image_path = create_demo_image()
        
        # Process the demo image
        pipeline.process_image(demo_image_path)
        
        # Save results
        pipeline.save_results()
        
        print("\n" + "="*60)
        print("DEMO COMPLETE")
        print("Check the 'output' folder for results:")
        print("  - pothole_detections.json: All detection data")
        print("  - potholes.geojson: Mapping data for GIS")
        print("  - annotated_*.jpg: Images with measurements")
        print("  - summary.json: Statistics summary")
        print("="*60)


def create_demo_calibration():
    """
    Create synthetic calibration data for demo
    """
    # Typical smartphone camera parameters
    K = np.array([
        [1200, 0, 960],
        [0, 1200, 540],
        [0, 0, 1]
    ], dtype=np.float32)
    
    dist_coeffs = np.array([-0.1, 0.05, 0.001, 0.001, 0.0], dtype=np.float32)
    
    calibration_data = {
        'camera_matrix': K,
        'dist_coeffs': dist_coeffs,
        'image_shape': (1080, 1920),
        'chessboard_size': (9, 6),
        'square_size': 0.025
    }
    
    with open("camera_calibration.pkl", 'wb') as f:
        pickle.dump(calibration_data, f)
    
    print("  ✓ Synthetic calibration created")


def create_demo_imu_data(imu_processor):
    """
    Create synthetic IMU data for demo
    """
    # Simulate walking with slight vertical movement
    duration = 10  # seconds
    sampling_rate = 100
    num_samples = duration * sampling_rate
    
    timestamps = np.linspace(0, duration, num_samples)
    
    # Simulate height variation (walking bounce)
    # Simple sinusoidal vertical movement
    t = timestamps
    vertical_accel = 0.2 * np.sin(2 * np.pi * 1.0 * t)  # 1 Hz bounce
    
    # Add gravity (will be removed by filter)
    accel_z = vertical_accel + 9.81
    
    # Other axes (minimal movement)
    accel_x = np.zeros_like(t)
    accel_y = np.zeros_like(t)
    
    # Gyroscope (small orientation changes)
    gyro_x = 0.05 * np.sin(2 * np.pi * 0.5 * t)
    gyro_y = 0.03 * np.cos(2 * np.pi * 0.5 * t)
    gyro_z = np.zeros_like(t)
    
    # Add samples
    for i in range(num_samples):
        imu_processor.add_imu_sample(
            timestamps[i],
            accel_x[i], accel_y[i], accel_z[i],
            gyro_x[i], gyro_y[i], gyro_z[i]
        )
    
    # Process to get height tracking
    imu_processor.process_imu_sequence()
    
    print("  ✓ Synthetic IMU data created")


def create_demo_gps_data(gps_mapper):
    """
    Create synthetic GPS track for demo
    """
    # Simulate a straight road segment
    start_lat = 40.7128  # New York City
    start_lon = -74.0060
    
    # Add points every 10 meters for 100 meters
    num_points = 11
    for i in range(num_points):
        # Move south approximately 10m per step (0.00009 deg ≈ 10m)
        lat = start_lat - i * 0.00009
        lon = start_lon
        timestamp = i * 1.0  # 1 second per point
        
        gps_mapper.add_location(lat, lon, timestamp)
    
    print("  ✓ Synthetic GPS track created")


def create_demo_image():
    """
    Create a synthetic image with a simulated pothole for demo
    """
    # Create blank road image
    img = np.ones((1080, 1920, 3), dtype=np.uint8) * 100  # Gray road
    
    # Add road texture (random noise)
    noise = np.random.randint(0, 30, img.shape, dtype=np.uint8)
    img = cv2.addWeighted(img, 0.7, noise, 0.3, 0)
    
    # Add lane markings
    cv2.line(img, (500, 900), (500, 180), (255, 255, 255), 10)
    cv2.line(img, (1420, 900), (1420, 180), (255, 255, 255), 10)
    
    # Add a simulated pothole (dark ellipse)
    cv2.ellipse(img, (960, 540), (150, 100), 0, 0, 360, (30, 30, 30), -1)
    cv2.ellipse(img, (960, 540), (140, 90), 0, 0, 360, (20, 20, 20), -1)
    
    # Add crack details
    cv2.line(img, (860, 540), (1060, 540), (10, 10, 10), 5)
    cv2.line(img, (960, 440), (960, 640), (10, 10, 10), 5)
    
    # Add some shadows
    cv2.ellipse(img, (980, 560), (30, 20), 0, 0, 360, (0, 0, 0), -1)
    
    # Save image
    os.makedirs("demo_images", exist_ok=True)
    img_path = "demo_images/pothole_demo.jpg"
    cv2.imwrite(img_path, img)
    
    print(f"  ✓ Synthetic image created: {img_path}")
    return img_path


# ============================================================================
# SCRIPT ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    # Create output directory
    os.makedirs("output", exist_ok=True)
    
    # Run main function
    main()