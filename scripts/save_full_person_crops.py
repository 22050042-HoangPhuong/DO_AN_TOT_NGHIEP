import cv2

f_ped = cv2.imread('scripts/frame_6s.jpg')
cv2.imwrite('scripts/ped_full_person.jpg', f_ped[386:1074, 1578:1916])

f_130 = cv2.imread('scripts/frame_130.jpg')
cv2.imwrite('scripts/130_full_person.jpg', f_130[230:1076, 897:1367])

f_306 = cv2.imread('scripts/frame_306.jpg')
cv2.imwrite('scripts/306_full_person.jpg', f_306[137:1067, 1492:1919])

print("Saved full person crops for ped, 130, 306")
