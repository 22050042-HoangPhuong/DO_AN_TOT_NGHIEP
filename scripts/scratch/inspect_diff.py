import cv2
import numpy as np

# Load the frames
f_ped = cv2.imread('scripts/frame_6s.jpg')
f_130 = cv2.imread('scripts/frame_130.jpg')
f_306 = cv2.imread('scripts/frame_306.jpg')

# Look at the head bounding boxes and person bounding boxes
# 1. Pedestrian at 6s:
# Head: [1661, 372, 1812, 573] -> center x = 1736, width = 151, height = 201
# Person: [1578, 386, 1916, 1074] -> center x = 1747, width = 338, height = 688
# Notice: In frame_6s, width of frame is 1920.
# The pedestrian is standing at x=1736, which is > 90% of the frame (on the far right sidewalk!).
# What about his vertical position? From y=386 to y=1074 (bottom of frame).

# 2. Rider in frame 130:
# Head: [1012, 220, 1208, 423] -> center x = 1110, width = 196, height = 203
# Person: [897, 230, 1367, 1076] -> center x = 1132, width = 470, height = 846
# Notice: In frame 130, center x is 1110 / 1920 = 0.578 (RIGHT IN THE MIDDLE OF THE ROAD!).
# A person right in the middle of a vehicular roadway moving at speed!

# 3. Rider in frame 306:
# Head: [1703, 125, 1920, 418] -> center x = 1811
# Person: [1492, 137, 1919, 1067]
# Look at the head motion between frame 304, 306, 308:
# Does the head move fast?
print("Frame 130 vs 306 vs Pedestrian coordinates:")
print("Pedestrian: x in [1578, 1916], y in [386, 1074]")
print("130 Rider: x in [897, 1367], y in [230, 1076]")
print("306 Rider: x in [1492, 1919], y in [137, 1067]")
