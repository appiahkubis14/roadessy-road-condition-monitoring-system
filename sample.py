"""
Sample IMU Data Generator for Pothole Detection Project
Generates realistic accelerometer and gyroscope data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os

class IMUDataGenerator:
    """
    Generate realistic IMU data for testing pothole detection pipeline
    """
    
    def __init__(self, duration_seconds=30, sampling_rate=100):
        """
        Initialize generator
        
        Args:
            duration_seconds: Total duration of data collection in seconds
            sampling_rate: IMU sampling rate in Hz (typical smartphone: 100Hz)
        """
        self.duration = duration_seconds
        self.sampling_rate = sampling_rate
        self.num_samples = duration_seconds * sampling_rate
        self.dt = 1.0 / sampling_rate
        
        # Time array
        self.t = np.linspace(0, duration_seconds, self.num_samples)
        
        # Constants
        self.gravity = 9.81  # m/s²
        
        print(f"📊 IMU Data Generator Initialized")
        print(f"   Duration: {duration_seconds}s")
        print(f"   Sampling Rate: {sampling_rate}Hz")
        print(f"   Total Samples: {self.num_samples}")
    
    def generate_walking_motion(self):
        """
        Generate IMU data simulating a person walking
        """
        print("\n🚶 Generating walking motion data...")
        
        # Base acceleration (gravity on Z-axis when stationary)
        accel_x = np.zeros(self.num_samples)
        accel_y = np.zeros(self.num_samples)
        accel_z = np.ones(self.num_samples) * self.gravity
        
        # Add walking pattern (step frequency ~2Hz)
        step_frequency = 2.0  # 2 steps per second
        walking_amplitude = 1.5  # m/s²
        
        # Forward/backward acceleration (X-axis)
        accel_x += walking_amplitude * np.sin(2 * np.pi * step_frequency * self.t)
        
        # Lateral sway (Y-axis)
        accel_y += 0.5 * walking_amplitude * np.sin(2 * np.pi * step_frequency/2 * self.t)
        
        # Vertical bounce (Z-axis) - remove gravity effect for variation
        accel_z += 2.0 * np.sin(2 * np.pi * step_frequency * 2 * self.t)
        
        # Add noise
        accel_x += np.random.normal(0, 0.1, self.num_samples)
        accel_y += np.random.normal(0, 0.1, self.num_samples)
        accel_z += np.random.normal(0, 0.15, self.num_samples)
        
        return accel_x, accel_y, accel_z
    
    def generate_vehicle_motion(self):
        """
        Generate IMU data simulating a vehicle moving
        """
        print("\n🚗 Generating vehicle motion data...")
        
        # Base acceleration
        accel_x = np.zeros(self.num_samples)
        accel_y = np.zeros(self.num_samples)
        accel_z = np.ones(self.num_samples) * self.gravity
        
        # Vehicle motion profile
        # Acceleration phase (0-10s)
        accel_x[:self.num_samples//3] = 2.0 * np.linspace(1, 0, self.num_samples//3)
        
        # Constant speed phase (10-20s)
        accel_x[self.num_samples//3:2*self.num_samples//3] = 0.1 * np.random.randn(self.num_samples//3)
        
        # Deceleration phase (20-30s)
        accel_x[2*self.num_samples//3:] = -1.5 * np.linspace(0, 1, self.num_samples - 2*self.num_samples//3)
        
        # Add road bumps (pothole events)
        for i in range(5):  # 5 bumps
            bump_time = i * self.duration / 5
            bump_idx = int(bump_time * self.sampling_rate)
            if bump_idx < self.num_samples:
                # Bump causes vertical and lateral acceleration
                bump_duration = 10  # samples
                end_idx = min(bump_idx + bump_duration, self.num_samples)
                accel_z[bump_idx:end_idx] += 5.0 * np.hanning(end_idx - bump_idx)
                accel_y[bump_idx:end_idx] += 2.0 * np.hanning(end_idx - bump_idx)
        
        # Add noise
        accel_x += np.random.normal(0, 0.2, self.num_samples)
        accel_y += np.random.normal(0, 0.2, self.num_samples)
        accel_z += np.random.normal(0, 0.2, self.num_samples)
        
        return accel_x, accel_y, accel_z
    
    def generate_gyroscope_data(self, motion_type='walking'):
        """
        Generate realistic gyroscope data (angular velocity)
        """
        print(f"\n🔄 Generating gyroscope data for {motion_type}...")
        
        # Gyroscope measures angular velocity in rad/s
        gyro_x = np.zeros(self.num_samples)
        gyro_y = np.zeros(self.num_samples)
        gyro_z = np.zeros(self.num_samples)
        
        if motion_type == 'walking':
            # Walking causes small rotations
            step_frequency = 2.0
            gyro_x = 0.2 * np.sin(2 * np.pi * step_frequency * self.t)
            gyro_y = 0.1 * np.cos(2 * np.pi * step_frequency * self.t)
            gyro_z = 0.05 * np.sin(2 * np.pi * step_frequency/2 * self.t)
            
        elif motion_type == 'vehicle':
            # Vehicle turns and road curvature
            # Simulate a couple of turns
            for i in range(3):
                turn_time = i * self.duration / 3
                turn_idx = int(turn_time * self.sampling_rate)
                turn_duration = int(2 * self.sampling_rate)  # 2-second turn
                if turn_idx + turn_duration < self.num_samples:
                    # Yaw rotation (turning)
                    gyro_z[turn_idx:turn_idx+turn_duration] = 0.3 * np.sin(
                        np.linspace(0, np.pi, turn_duration)
                    )
        
        # Add noise
        gyro_x += np.random.normal(0, 0.01, self.num_samples)
        gyro_y += np.random.normal(0, 0.01, self.num_samples)
        gyro_z += np.random.normal(0, 0.01, self.num_samples)
        
        return gyro_x, gyro_y, gyro_z
    
    def calculate_height_from_imu(self, accel_z, initial_height=1.2):
        """
        Calculate height from vertical acceleration (double integration)
        This is what your pipeline does!
        """
        print("\n📏 Calculating height from IMU data...")
        
        # Remove gravity
        accel_z_linear = accel_z - self.gravity
        
        # Integrate to get velocity
        velocity = np.cumsum(accel_z_linear) * self.dt
        
        # High-pass filter to remove drift
        from scipy import signal
        b, a = signal.butter(2, 0.5, 'high', fs=self.sampling_rate)
        velocity = signal.filtfilt(b, a, velocity)
        
        # Integrate to get displacement
        height_change = np.cumsum(velocity) * self.dt
        
        # Add initial height
        height = initial_height + height_change
        
        return height, velocity
    
    def generate_pothole_events(self):
        """
        Generate timestamps where potholes are detected
        """
        # Random pothole locations (between 5-25 seconds)
        num_potholes = np.random.randint(3, 8)
        pothole_times = np.random.uniform(5, 25, num_potholes)
        pothole_times = np.sort(pothole_times)
        
        pothole_sizes = np.random.uniform(0.2, 0.8, num_potholes)  # meters
        pothole_depths = np.random.uniform(0.05, 0.15, num_potholes)  # meters
        
        potholes = []
        for i, t in enumerate(pothole_times):
            potholes.append({
                'timestamp': t,
                'width': pothole_sizes[i],
                'length': pothole_sizes[i] * np.random.uniform(0.8, 1.2),
                'depth': pothole_depths[i],
                'severity': 'High' if pothole_sizes[i] > 0.5 else 'Medium' if pothole_sizes[i] > 0.3 else 'Low'
            })
        
        return potholes
    
    def create_sample_data(self, motion_type='walking', filename='imu_data.csv'):
        """
        Create complete sample IMU dataset
        """
        print("=" * 60)
        print("GENERATING SAMPLE IMU DATA")
        print("=" * 60)
        
        # Generate acceleration data
        if motion_type == 'walking':
            accel_x, accel_y, accel_z = self.generate_walking_motion()
        else:
            accel_x, accel_y, accel_z = self.generate_vehicle_motion()
        
        # Generate gyroscope data
        gyro_x, gyro_y, gyro_z = self.generate_gyroscope_data(motion_type)
        
        # Calculate height from IMU (this is what your pipeline does!)
        height, velocity = self.calculate_height_from_imu(accel_z)
        
        # Generate pothole events
        potholes = self.generate_pothole_events()
        
        # Create timestamps (starting from now)
        start_time = datetime.now()
        timestamps = [start_time + timedelta(seconds=t) for t in self.t]
        
        # Create DataFrame
        df = pd.DataFrame({
            'timestamp': timestamps,
            'timestamp_seconds': self.t,
            'accel_x': accel_x,
            'accel_y': accel_y,
            'accel_z': accel_z,
            'gyro_x': gyro_x,
            'gyro_y': gyro_y,
            'gyro_z': gyro_z,
            'height_m': height,
            'velocity_m_s': velocity
        })
        
        # Add pothole markers (1 when pothole is present)
        df['pothole_detected'] = 0
        for p in potholes:
            # Mark 0.5 seconds around pothole
            p_idx = int(p['timestamp'] * self.sampling_rate)
            start_idx = max(0, p_idx - int(0.25 * self.sampling_rate))
            end_idx = min(self.num_samples, p_idx + int(0.25 * self.sampling_rate))
            df.loc[start_idx:end_idx, 'pothole_detected'] = 1
        
        # Save to CSV
        df.to_csv(filename, index=False)
        print(f"\n✅ Sample IMU data saved to: {filename}")
        
        # Create visualization
        self.plot_data(df, potholes, motion_type)
        
        # Print summary
        print("\n📊 Data Summary:")
        print(f"   Total samples: {len(df)}")
        print(f"   Duration: {self.duration:.1f} seconds")
        print(f"   Initial height: {height[0]:.3f}m")
        print(f"   Final height: {height[-1]:.3f}m")
        print(f"   Height range: {height.min():.3f} - {height.max():.3f}m")
        print(f"   Potholes detected: {len(potholes)}")
        
        # Print pothole details
        if potholes:
            print("\n🕳️ Pothole Events:")
            for i, p in enumerate(potholes):
                print(f"   {i+1}. Time: {p['timestamp']:.1f}s, Size: {p['width']:.2f}m x {p['length']:.2f}m, Severity: {p['severity']}")
        
        return df
    
    def plot_data(self, df, potholes, motion_type):
        """
        Create visualization of IMU data
        """
        print("\n📈 Creating visualization...")
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 10))
        
        # Plot acceleration
        axes[0].plot(df['timestamp_seconds'], df['accel_x'], label='X', alpha=0.7)
        axes[0].plot(df['timestamp_seconds'], df['accel_y'], label='Y', alpha=0.7)
        axes[0].plot(df['timestamp_seconds'], df['accel_z'], label='Z', alpha=0.7)
        axes[0].set_ylabel('Acceleration (m/s²)')
        axes[0].set_title(f'Accelerometer Data - {motion_type} motion')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Mark potholes
        for p in potholes:
            axes[0].axvline(x=p['timestamp'], color='red', linestyle='--', alpha=0.5)
        
        # Plot gyroscope
        axes[1].plot(df['timestamp_seconds'], df['gyro_x'], label='X', alpha=0.7)
        axes[1].plot(df['timestamp_seconds'], df['gyro_y'], label='Y', alpha=0.7)
        axes[1].plot(df['timestamp_seconds'], df['gyro_z'], label='Z', alpha=0.7)
        axes[1].set_ylabel('Angular Velocity (rad/s)')
        axes[1].set_title('Gyroscope Data')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Plot height
        axes[2].plot(df['timestamp_seconds'], df['height_m'], color='green', linewidth=2)
        axes[2].set_ylabel('Height (m)')
        axes[2].set_title('Camera Height from IMU Integration')
        axes[2].grid(True, alpha=0.3)
        
        # Plot pothole detection markers
        axes[3].fill_between(df['timestamp_seconds'], 0, df['pothole_detected'], 
                            color='red', alpha=0.5, label='Pothole detected')
        axes[3].set_xlabel('Time (seconds)')
        axes[3].set_ylabel('Detection')
        axes[3].set_title('Pothole Detection Events')
        axes[3].set_ylim(-0.1, 1.1)
        axes[3].legend()
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_filename = f"imu_data_visualization_{motion_type}.png"
        plt.savefig(plot_filename, dpi=150)
        print(f"✅ Visualization saved to: {plot_filename}")
        
        plt.show()


def generate_gps_data(imu_df, filename='gps_data.csv'):
    """
    Generate matching GPS data for the IMU timestamps
    """
    print("\n🌍 Generating GPS data...")
    
    # Start coordinates (e.g., a location in your city)
    start_lat = 40.7128  # New York latitude
    start_lon = -74.0060  # New York longitude
    
    # Movement: approximately 1.4 m/s (5 km/h walking speed)
    # 0.00001 degrees ≈ 1.1 meters
    speed_lat = 0.00001  # degrees per second
    speed_lon = -0.000005
    
    num_samples = len(imu_df)
    timestamps = imu_df['timestamp']
    seconds = imu_df['timestamp_seconds'].values
    
    # Calculate GPS positions
    latitudes = start_lat + seconds * speed_lat + np.random.normal(0, 0.000001, num_samples)
    longitudes = start_lon + seconds * speed_lon + np.random.normal(0, 0.000001, num_samples)
    
    # Create GPS DataFrame
    gps_df = pd.DataFrame({
        'timestamp': timestamps,
        'timestamp_seconds': seconds,
        'latitude': latitudes,
        'longitude': longitudes,
        'altitude': imu_df['height_m'] + 10,  # Ground elevation + camera height
        'speed': np.sqrt(speed_lat**2 + speed_lon**2) * 111000,  # approximate m/s
    })
    
    # Save to CSV
    gps_df.to_csv(filename, index=False)
    print(f"✅ GPS data saved to: {filename}")
    
    # Create GPS track visualization
    plt.figure(figsize=(10, 8))
    plt.plot(longitudes, latitudes, 'b-', alpha=0.7, linewidth=2)
    plt.scatter(longitudes[0], latitudes[0], c='green', s=100, label='Start', marker='o')
    plt.scatter(longitudes[-1], latitudes[-1], c='red', s=100, label='End', marker='s')
    
    # Mark pothole locations
    pothole_indices = imu_df[imu_df['pothole_detected'] == 1].index
    if len(pothole_indices) > 0:
        plt.scatter(longitudes[pothole_indices], latitudes[pothole_indices], 
                   c='red', s=50, label='Potholes', marker='x', alpha=0.8)
    
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('GPS Track with Pothole Locations')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save GPS plot
    plt.savefig('gps_track.png', dpi=150)
    print("✅ GPS track visualization saved to: gps_track.png")
    
    return gps_df


def create_complete_dataset(motion_type='walking'):
    """
    Create complete dataset with IMU, GPS, and pothole information
    """
    print("\n" + "="*60)
    print("CREATING COMPLETE TEST DATASET")
    print("="*60)
    
    # Create output directory
    os.makedirs('test_data', exist_ok=True)
    
    # Generate IMU data
    generator = IMUDataGenerator(duration_seconds=30, sampling_rate=100)
    imu_df = generator.create_sample_data(
        motion_type=motion_type, 
        filename='test_data/imu_data.csv'
    )
    
    # Generate matching GPS data
    gps_df = generate_gps_data(imu_df, filename='test_data/gps_data.csv')
    
    # Create a combined log file
    with open('test_data/data_log.txt', 'w') as f:
        f.write("TEST DATASET FOR POTHOLE DETECTION\n")
        f.write("="*60 + "\n\n")
        f.write(f"Motion type: {motion_type}\n")
        f.write(f"Duration: {generator.duration} seconds\n")
        f.write(f"Sampling rate: {generator.sampling_rate} Hz\n")
        f.write(f"Total IMU samples: {len(imu_df)}\n")
        f.write(f"Total GPS samples: {len(gps_df)}\n\n")
        
        # Pothole summary
        pothole_count = imu_df['pothole_detected'].sum() / (0.5 * generator.sampling_rate)
        f.write(f"Pothole events: {int(pothole_count)}\n")
        f.write(f"Height range: {imu_df['height_m'].min():.3f} - {imu_df['height_m'].max():.3f} m\n")
    
    print("\n✅ Complete dataset created in 'test_data/' folder:")
    print("   - test_data/imu_data.csv")
    print("   - test_data/gps_data.csv")
    print("   - test_data/data_log.txt")
    print("   - imu_data_visualization_*.png")
    print("   - gps_track.png")
    
    return imu_df, gps_df


if __name__ == "__main__":
    import sys
    
    print("\n📱 IMU DATA GENERATOR FOR POTHOLE DETECTION")
    print("="*60)
    
    # Choose motion type
    print("\nSelect motion type:")
    print("1. Walking (pedestrian survey)")
    print("2. Vehicle (car survey)")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == '1':
        motion_type = 'walking'
    elif choice == '2':
        motion_type = 'vehicle'
    else:
        print("Invalid choice. Using walking as default.")
        motion_type = 'walking'
    
    # Generate dataset
    imu_df, gps_df = create_complete_dataset(motion_type)
    
    print("\n" + "="*60)
    print("✅ DATASET GENERATION COMPLETE!")
    print("="*60)
    print("\nYou can now run your pothole detection pipeline with:")
    print("python pothole_pipeline.py --mode process --input your_image.jpg --imu test_data/imu_data.csv --gps test_data/gps_data.csv")