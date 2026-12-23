import cv2

c_ped = cv2.imread('scripts/crop_frame_6s_head0.jpg')
c_130 = cv2.imread('scripts/crop_130_person.jpg')
c_306 = cv2.imread('scripts/crop_306_person.jpg')

print(f"c_ped shape: {c_ped.shape if c_ped is not None else None}")
print(f"c_130 shape: {c_130.shape if c_130 is not None else None}")
print(f"c_306 shape: {c_306.shape if c_306 is not None else None}")
