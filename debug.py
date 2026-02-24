"""
COMPLETE CAMERA CALIBRATION SOLUTION
For WhatsApp images with 12x9 square chessboard
"""

import cv2
import numpy as np
import pickle
import os
import glob
from pathlib import Path

class ChessboardDetector:
    """
    Dedicated chessboard detection with multiple strategies
    """
    
    def __init__(self, inner_corners=(11, 8)):
        """
        Args:
            inner_corners: (width, height) of inner corners
                          For 12x9 squares = (11, 8)
        """
        self.inner_corners = inner_corners
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
    def enhance_image(self, image):
        """
        Apply multiple enhancement techniques
        """
        enhanced_versions = []
        
        # Original grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enhanced_versions.append(('original', gray))
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        clahe_img = clahe.apply(gray)
        enhanced_versions.append(('clahe', clahe_img))
        
        # Gamma correction
        gamma = 1.5
        gamma_corrected = np.power(gray / 255.0, gamma) * 255.0
        gamma_corrected = gamma_corrected.astype(np.uint8)
        enhanced_versions.append(('gamma', gamma_corrected))
        
        # Sharpening
        kernel = np.array([[-1,-1,-1],
                          [-1, 9,-1],
                          [-1,-1,-1]])
        sharpened = cv2.filter2D(gray, -1, kernel)
        enhanced_versions.append(('sharpened', sharpened))
        
        # Bilateral filter (preserves edges while reducing noise)
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        enhanced_versions.append(('bilateral', bilateral))
        
        return enhanced_versions
    
    def detect_with_multiple_methods(self, image):
        """
        Try multiple detection methods on enhanced images
        """
        # Get enhanced versions
        enhanced_versions = self.enhance_image(image)
        
        # Detection flags to try
        flag_configs = [
            {'flags': None, 'name': 'Default'},
            {'flags': cv2.CALIB_CB_ADAPTIVE_THRESH, 'name': 'Adaptive'},
            {'flags': cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE, 
             'name': 'Adaptive+Normalize'},
            {'flags': cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK, 
             'name': 'All flags'},
        ]
        
        # Try all combinations
        for version_name, enhanced_img in enhanced_versions:
            for flag_config in flag_configs:
                try:
                    if flag_config['flags'] is None:
                        ret, corners = cv2.findChessboardCorners(
                            enhanced_img, self.inner_corners, None
                        )
                    else:
                        ret, corners = cv2.findChessboardCorners(
                            enhanced_img, self.inner_corners, flag_config['flags']
                        )
                    
                    if ret:
                        # Refine corners
                        corners_refined = cv2.cornerSubPix(
                            enhanced_img, corners, (11, 11), (-1, -1), self.criteria
                        )
                        return True, corners_refined, f"{version_name}-{flag_config['name']}"
                        
                except Exception as e:
                    continue
        
        return False, None, None
    
    def draw_detection(self, image, corners, filename="detected.jpg"):
        """
        Draw detected corners on image for verification
        """
        img_copy = image.copy()
        cv2.drawChessboardCorners(img_copy, self.inner_corners, corners, True)
        
        # Add text
        h, w = img_copy.shape[:2]
        cv2.putText(img_copy, f"Detected: {self.inner_corners[0]}x{self.inner_corners[1]} corners", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imwrite(filename, img_copy)
        return img_copy


class CameraCalibrator:
    """
    Camera calibration with robust chessboard detection
    """
    
    def __init__(self, chessboard_size=(11, 8), square_size_mm=25):
        """
        Initialize calibrator
        
        Args:
            chessboard_size: Number of INNER corners (width, height)
                           For 12x9 squares = (11, 8)
            square_size_mm: Size of each square in millimeters
        """
        self.inner_corners = chessboard_size
        self.square_size_m = square_size_mm / 1000.0
        
        # Initialize detector
        self.detector = ChessboardDetector(inner_corners=chessboard_size)
        
        # Prepare object points
        self.object_points = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.object_points[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.object_points *= self.square_size_m
        
        # Storage
        self.object_points_list = []
        self.image_points_list = []
        self.image_shape = None
        self.image_names = []
        
        # Results
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        
        print(f"\n{'='*60}")
        print("CAMERA CALIBRATOR INITIALIZED")
        print(f"{'='*60}")
        print(f"Chessboard: {chessboard_size[0]+1}x{chessboard_size[1]+1} squares")
        print(f"Inner corners: {chessboard_size[0]}x{chessboard_size[1]}")
        print(f"Square size: {square_size_mm}mm ({self.square_size_m:.3f}m)")
        print(f"{'='*60}\n")
    
    def process_image(self, image_path):
        """
        Process a single image and detect chessboard
        """
        img_name = os.path.basename(image_path)
        print(f"\nProcessing: {img_name}")
        
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            print(f"  ❌ Cannot read image")
            return False
        
        # Set image shape if not set
        if self.image_shape is None:
            self.image_shape = img.shape[:2][::-1]
            print(f"  Image size: {self.image_shape[0]}x{self.image_shape[1]}")
        
        # Detect chessboard
        ret, corners, method = self.detector.detect_with_multiple_methods(img)
        
        if ret:
            # Add to calibration data
            self.object_points_list.append(self.object_points)
            self.image_points_list.append(corners)
            self.image_names.append(img_name)
            
            print(f"  ✅ DETECTED! Method: {method}")
            print(f"  Total valid images: {len(self.image_points_list)}")
            
            # Save detection image for first few successful detections
            if len(self.image_points_list) <= 3:
                debug_filename = f"detection_{len(self.image_points_list)}_{img_name}"
                self.detector.draw_detection(img, corners, debug_filename)
                print(f"  Saved detection to: {debug_filename}")
            
            return True
        else:
            print(f"  ❌ No chessboard found")
            
            # Save failed image for inspection (first few only)
            failed_dir = "failed_detections"
            os.makedirs(failed_dir, exist_ok=True)
            if len(glob.glob(f"{failed_dir}/*")) < 5:
                cv2.imwrite(f"{failed_dir}/failed_{img_name}", img)
            
            return False
    
    def calibrate(self):
        """
        Perform camera calibration
        """
        if len(self.image_points_list) < 5:
            print(f"\n❌ Not enough valid images: {len(self.image_points_list)}/5 minimum")
            return False
        
        print(f"\n{'='*60}")
        print(f"CALIBRATING WITH {len(self.image_points_list)} IMAGES")
        print(f"{'='*60}")
        
        # Perform calibration
        ret, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
            self.object_points_list,
            self.image_points_list,
            self.image_shape,
            None, None
        )
        
        if ret:
            # Calculate reprojection error
            mean_error = 0
            for i in range(len(self.object_points_list)):
                img_points2, _ = cv2.projectPoints(
                    self.object_points_list[i],
                    self.rvecs[i], 
                    self.tvecs[i],
                    self.camera_matrix, 
                    self.dist_coeffs
                )
                error = cv2.norm(self.image_points_list[i], img_points2, cv2.NORM_L2) / len(img_points2)
                mean_error += error
            
            self.reprojection_error = mean_error / len(self.object_points_list)
            
            # Print results
            print(f"\n✅ CALIBRATION SUCCESSFUL!")
            print(f"\n📷 Camera Matrix (Intrinsic Parameters K):")
            print(self.camera_matrix)
            
            print(f"\n🔧 Distortion Coefficients:")
            print(self.dist_coeffs.ravel())
            
            print(f"\n📏 Focal Length: fx={self.camera_matrix[0,0]:.2f}, fy={self.camera_matrix[1,1]:.2f}")
            print(f"📍 Principal Point: cx={self.camera_matrix[0,2]:.2f}, cy={self.camera_matrix[1,2]:.2f}")
            print(f"📊 Reprojection Error: {self.reprojection_error:.4f} pixels")
            
            return True
        else:
            print(f"\n❌ Calibration failed")
            return False
    
    def save_results(self, filepath="camera_calibration"):
        """
        Save calibration results in multiple formats
        """
        # Save as pickle
        calibration_data = {
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs,
            'rvecs': self.rvecs,
            'tvecs': self.tvecs,
            'image_shape': self.image_shape,
            'inner_corners': self.inner_corners,
            'square_size_m': self.square_size_m,
            'reprojection_error': self.reprojection_error,
            'image_names': self.image_names
        }
        
        with open(f"{filepath}.pkl", 'wb') as f:
            pickle.dump(calibration_data, f)
        
        # Save as text
        with open(f"{filepath}.txt", 'w') as f:
            f.write("CAMERA CALIBRATION RESULTS\n")
            f.write("="*60 + "\n\n")
            f.write(f"Chessboard: {self.inner_corners[0]+1}x{self.inner_corners[1]+1} squares\n")
            f.write(f"Inner corners: {self.inner_corners[0]}x{self.inner_corners[1]}\n")
            f.write(f"Square size: {self.square_size_m*1000:.1f}mm\n")
            f.write(f"Images used: {len(self.image_names)}\n\n")
            f.write("Camera Matrix (K):\n")
            f.write(str(self.camera_matrix) + "\n\n")
            f.write("Distortion Coefficients:\n")
            f.write(str(self.dist_coeffs.ravel()) + "\n\n")
            f.write(f"Reprojection Error: {self.reprojection_error:.6f}\n")
        
        print(f"\n✅ Results saved to:")
        print(f"   - {filepath}.pkl (Python pickle)")
        print(f"   - {filepath}.txt (Human readable)")
    
    def test_undistortion(self, test_image_path):
        """
        Test undistortion on a sample image
        """
        if self.camera_matrix is None:
            print("❌ No calibration data. Run calibrate() first.")
            return
        
        img = cv2.imread(test_image_path)
        if img is None:
            print(f"❌ Cannot read test image: {test_image_path}")
            return
        
        h, w = img.shape[:2]
        
        # Get optimal new camera matrix
        new_camera_matrix, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
        )
        
        # Undistort
        undistorted = cv2.undistort(
            img, self.camera_matrix, self.dist_coeffs, None, new_camera_matrix
        )
        
        # Crop to valid region
        x, y, w, h = roi
        undistorted = undistorted[y:y+h, x:x+w]
        
        # Save comparison
        os.makedirs("output", exist_ok=True)
        cv2.imwrite("output/original_test.jpg", img)
        cv2.imwrite("output/undistorted_test.jpg", undistorted)
        
        # Create side-by-side comparison
        h1, w1 = img.shape[:2]
        h2, w2 = undistorted.shape[:2]
        comparison = np.zeros((max(h1, h2), w1 + w2 + 10, 3), dtype=np.uint8)
        comparison[:h1, :w1] = img
        comparison[:h2, w1+10:w1+10+w2] = undistorted
        
        # Add labels
        cv2.putText(comparison, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(comparison, "Undistorted", (w1+20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imwrite("output/comparison.jpg", comparison)
        
        print("\n✅ Undistortion test complete:")
        print("   - output/original_test.jpg")
        print("   - output/undistorted_test.jpg")
        print("   - output/comparison.jpg")


def main():
    """
    Main calibration routine
    """
    print("\n" + "="*60)
    print("CAMERA CALIBRATION FOR WHATSAPP CHESSBOARD IMAGES")
    print("="*60)
    
    # Configuration - IMPORTANT: Update these values!
    CONFIG = {
        'inner_corners': (11, 8),      # For 12x9 square chessboard
        'square_size_mm': 25,           # Measure your printed square!
        'image_dir': 'calibration_images',
        'min_images': 5,                 # Minimum images needed
    }
    
    print(f"\nConfiguration:")
    print(f"  - Looking for {CONFIG['inner_corners'][0]}x{CONFIG['inner_corners'][1]} inner corners")
    print(f"  - Square size: {CONFIG['square_size_mm']}mm")
    print(f"  - Image directory: {CONFIG['image_dir']}/")
    
    # Check if directory exists
    if not os.path.exists(CONFIG['image_dir']):
        os.makedirs(CONFIG['image_dir'])
        print(f"\n✅ Created directory: {CONFIG['image_dir']}/")
        print(f"Please add your chessboard images to this folder and run again.")
        return
    
    # Get all images
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(CONFIG['image_dir'], ext)))
    
    if len(image_files) == 0:
        print(f"\n❌ No images found in '{CONFIG['image_dir']}/'")
        print(f"Please add your WhatsApp chessboard images to this folder.")
        return
    
    print(f"\n📸 Found {len(image_files)} images")
    
    # Initialize calibrator
    calibrator = CameraCalibrator(
        chessboard_size=CONFIG['inner_corners'],
        square_size_mm=CONFIG['square_size_mm']
    )
    
    # Process each image
    print("\n" + "="*60)
    print("PROCESSING IMAGES")
    print("="*60)
    
    successful = 0
    for img_path in sorted(image_files):
        if calibrator.process_image(img_path):
            successful += 1
    
    # Print summary
    print("\n" + "="*60)
    print(f"SUMMARY: {successful}/{len(image_files)} images successfully detected")
    print("="*60)
    
    # Check if we have enough images
    if successful < CONFIG['min_images']:
        print(f"\n❌ Need at least {CONFIG['min_images']} good images. Only have {successful}.")
        print("\nTroubleshooting Tips:")
        print("1. Check 'failed_detections/' folder to see which images failed")
        print("2. Make sure the ENTIRE chessboard is visible")
        print("3. Ensure good lighting - avoid glare and shadows")
        print("4. Take photos from different angles")
        print("5. Avoid blurry images - use a tripod")
        print("6. WhatsApp compresses images - try to use original photos if possible")
        return
    
    # Perform calibration
    if calibrator.calibrate():
        # Save results
        calibrator.save_results("camera_calibration")
        
        # Test on first image
        if successful > 0:
            # Find first successful image
            for img_path in image_files:
                if os.path.basename(img_path) in calibrator.image_names[:1]:
                    calibrator.test_undistortion(img_path)
                    break
        
        print("\n" + "="*60)
        print("✅ CALIBRATION COMPLETE!")
        print("="*60)
        print("\nFiles created:")
        print("  - camera_calibration.pkl (for Python)")
        print("  - camera_calibration.txt (human readable)")
        print("  - output/comparison.jpg (undistortion test)")
        print("  - detection_*.jpg (sample detections)")
    else:
        print("\n❌ Calibration failed")


if __name__ == "__main__":
    main()