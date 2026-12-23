import cv2
import numpy as np
from pathlib import Path

# Let's inspect what is in fed1e0ad7736/sub_1_plate.jpg by saving an ASCII representation or checking its histogram
img = cv2.imread("helmet_app/data/evidence/fed1e0ad7736/sub_1_plate.jpg")
print("Min, Max:", img.min(), img.max())
cv2.imwrite("helmet_app/data/evidence/debug_plate.jpg", img)
print("Saved debug_plate.jpg")
