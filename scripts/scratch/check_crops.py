import cv2

img_20 = cv2.imread('scripts/crop_20.0s_v0.jpg')
img_134 = cv2.imread('scripts/crop_134.0s_v0.jpg')
print(f"20s shape: {img_20.shape}, 134s shape: {img_134.shape}")
