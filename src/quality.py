import os
import cv2
import numpy as np
import pandas as pd

def check_image_quality(img_path):
    """
    Quality gate for retinal fundus images.
    Returns:
        (is_ungradable: bool, reason: str)
    """
    if not os.path.exists(img_path):
        return True, "missing_file"
    try:
        img = cv2.imread(img_path)
        if img is None:
            return True, "corrupt_file"
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        max_val = int(gray.max())
        mean_val = float(gray.mean())
        std_val = float(gray.std())
        
        # Completely black / underexposed (max intensity < 25 means no retina is visible)
        if max_val < 25 or mean_val < 6.0:
            return True, f"severe_underexposure_max_{max_val}"
            
        # Completely washed out / saturated white
        if mean_val > 220.0 and std_val < 20.0:
            return True, f"severe_overexposure_mean_{mean_val:.1f}"
            
        return False, "gradable"
    except Exception as e:
        return True, f"read_error_{str(e)}"
