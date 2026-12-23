import cv2

f130 = cv2.imread('scripts/frame_130.jpg')
f306 = cv2.imread('scripts/frame_306.jpg')

# Crop person in 130: [897.5, 230.0, 1367.1, 1076.8]
c130 = f130[200:1080, 850:1400]
cv2.imwrite('scripts/crop_130_person.jpg', c130)

# Crop person in 306: [1492.4, 137.3, 1919.0, 1067.4]
c306 = f306[100:1080, 1400:1920]
cv2.imwrite('scripts/crop_306_person.jpg', c306)

print("Saved crop_130_person.jpg and crop_306_person.jpg")
