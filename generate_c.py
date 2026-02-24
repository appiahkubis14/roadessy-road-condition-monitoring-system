"""
Generate professional printable chessboard for camera calibration
"""

import cv2
import numpy as np
from pathlib import Path

def create_professional_chessboard():
    """Create multiple chessboard patterns for different uses"""
    
    # Create output directory
    output_dir = "chessboard_patterns"
    Path(output_dir).mkdir(exist_ok=True)
    
    # Different sizes for different needs
    chessboards = [
        {
            'name': 'standard_9x6',
            'inner_corners': (9, 6),  # 9x6 inner corners (10x7 squares)
            'squares': (10, 7),
            'square_size': 120,  # pixels
            'description': 'Standard 9x6 inner corners (10x7 squares)'
        },
        {
            'name': 'large_12x9',
            'inner_corners': (12, 9),  # 12x9 inner corners (13x10 squares)
            'squares': (13, 10),
            'square_size': 80,  # pixels
            'description': 'Larger board for wide-angle lenses'
        }
    ]
    
    for board in chessboards:
        print(f"\nCreating {board['name']}...")
        print(f"Description: {board['description']}")
        
        # Calculate dimensions
        squares_x, squares_y = board['squares']
        square_size = board['square_size']
        
        width = squares_x * square_size
        height = squares_y * square_size
        
        # Create chessboard pattern
        chessboard = np.ones((height, width), dtype=np.uint8) * 255
        
        # Fill black squares
        for row in range(squares_y):
            for col in range(squares_x):
                if (row + col) % 2 == 0:  # Black squares at even positions
                    y1 = row * square_size
                    x1 = col * square_size
                    y2 = (row + 1) * square_size
                    x2 = (col + 1) * square_size
                    chessboard[y1:y2, x1:x2] = 0
        
        # Add thick white border
        border_size = 50
        chessboard = cv2.copyMakeBorder(
            chessboard, 
            border_size, border_size, border_size, border_size,
            cv2.BORDER_CONSTANT, 
            value=255
        )
        
        # Convert to color for annotations
        chessboard_color = cv2.cvtColor(chessboard, cv2.COLOR_GRAY2BGR)
        
        # Add corner markers for inner corners (for verification)
        inner_x, inner_y = board['inner_corners']
        for i in range(inner_x):
            for j in range(inner_y):
                x = border_size + (i + 1) * square_size + square_size // 2
                y = border_size + (j + 1) * square_size + square_size // 2
                cv2.circle(chessboard_color, (x, y), 5, (0, 255, 0), -1)
        
        # Add instructions on the image
        cv2.putText(
            chessboard_color, 
            f"Inner corners: {inner_x}x{inner_y} (Total squares: {squares_x}x{squares_y})",
            (border_size, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.8, 
            (0, 0, 255), 
            2
        )
        
        cv2.putText(
            chessboard_color,
            "Print this on matte paper - Measure square size after printing",
            (border_size, height + 2*border_size - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )
        
        # Save different versions
        # Version 1: With markers (for reference)
        cv2.imwrite(f"{output_dir}/{board['name']}_with_markers.png", chessboard_color)
        
        # Version 2: Clean version for printing
        chessboard_clean = cv2.cvtColor(chessboard, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(f"{output_dir}/{board['name']}_print.png", chessboard_clean)
        
        # Version 3: High contrast PDF-friendly version
        cv2.imwrite(f"{output_dir}/{board['name']}_high_contrast.jpg", chessboard, [cv2.IMWRITE_JPEG_QUALITY, 100])
        
        print(f"  ✓ Saved: {board['name']}_with_markers.png (for reference)")
        print(f"  ✓ Saved: {board['name']}_print.png (use this for printing)")
        print(f"  ✓ Saved: {board['name']}_high_contrast.jpg")
    
    print(f"\n✅ All chessboard patterns saved to '{output_dir}/' folder")
    print("\n📋 PRINTING INSTRUCTIONS:")
    print("1. Use *_print.png files for actual printing")
    print("2. Print on MATTE paper (avoid glossy - reduces glare)")
    print("3. Ensure the pattern fills most of the page")
    print("4. After printing, measure one square with a ruler")
    print("5. Note the measurement in mm (will be used in calibration)")

# Generate the chessboards
create_professional_chessboard()