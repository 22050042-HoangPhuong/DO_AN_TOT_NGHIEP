import cv2
import numpy as np

for name in ['ped_full_person', '130_full_person', '306_full_person']:
    img = cv2.imread(f'scripts/{name}.jpg')
    h, w = img.shape[:2]
    # Check bottom 30% of the crop
    bottom_part = img[int(h*0.65):, :]
    # Convert to grayscale and check edge density (legs vs motorcycle wheel/fender/tail)
    gray = cv2.cvtColor(bottom_part, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = np.count_nonzero(edges) / edges.size
    print(f"{name}: shape=({w}x{h}), aspect={h/w:.2f}, bottom_edge_ratio={edge_ratio:.3f}")
