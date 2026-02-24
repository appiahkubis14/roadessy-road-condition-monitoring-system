# Place chessboard images in 'calibration_images' folder first
python pothole_pipeline.py --mode calibrate

# Single image
python pothole_pipeline.py --mode process --input road_image.jpg --imu imu_data.csv --gps gps_data.csv --height 1.2

# Directory of images
python pothole_pipeline.py --mode process --input ./road_images/ --imu imu_data.csv --gps gps_data.csv

# Video file
python pothole_pipeline.py --mode process --input road_video.mp4 --imu imu_data.csv --gps gps_data.csv

python pothole_pipeline.py --mode demo