import os
import cv2
import numpy as np

def check_image_quality(img_path):
    """
    Automated multi-criteria quality gate for retinal fundus photographs.
    Detects severe underexposure (black images/sensor failure), severe overexposure
    (blown-out flash saturation), and severe out-of-focus blur.
    
    Returns:
        (is_ungradable: bool, reason: str)
    """
    if not os.path.exists(img_path):
        return True, "missing_file"
    try:
        img = cv2.imread(img_path)
        if img is None:
            return True, "corrupt_file"
            
        # Standardized assessment on normalized 256x256 resolution
        small = cv2.resize(img, (256, 256))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        
        mean_val = float(gray.mean())
        std_val = float(gray.std())
        max_val = int(gray.max())
        lap_small = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        
        # 1. Severe underexposure / pitch black photograph (sensor failure or closed shutter)
        if mean_val < 12.0 or max_val < 25:
            return True, f"severe_underexposure_mean_{mean_val:.1f}"
            
        # 2. Severe overexposure / blown-out flash saturation
        # Flash hotspots create intense local saturation with extreme variance (std > 85 when mean > 165, or mean > 190).
        # Valid bright retinas maintain uniform illumination with std <= 65.
        if (mean_val > 165.0 and std_val > 85.0) or mean_val > 190.0:
            return True, f"severe_overexposure_flash_mean_{mean_val:.1f}_std_{std_val:.1f}"
            
        # 3. Severe out-of-focus blur or featureless artifact
        # Empirical threshold: ungradable blurred images have lap_small < 15.0,
        # whereas sharp clinical retinas have lap_small > 50.0.
        if lap_small < 15.0:
            return True, f"severe_blur_lap_{lap_small:.2f}"
            
        return False, "gradable"
    except Exception as e:
        return True, f"read_error_{str(e)}"
