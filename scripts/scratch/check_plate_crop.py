import cv2
import numpy as np

img = cv2.imread("helmet_app/data/evidence/fed1e0ad7736/sub_1_plate.jpg")
print("Image shape:", img.shape if img is not None else None)
print("Mean brightness:", np.mean(img) if img is not None else None)
