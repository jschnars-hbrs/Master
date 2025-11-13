from PIL import Image
import numpy as np

scale = 30    # scale factor
w, h = 60 * scale, 45 * scale       # scaled image size
distance = 1  # m
size_of_pattern = 10
dot_size = 1
####################
imgArray = np.zeros((h, w), dtype=np.uint8)



for i in range(size_of_pattern):
    for j in range(size_of_pattern):

       
        cx = int((j + 0.5) * w / size_of_pattern)
        cy = int((i + 0.5) * h / size_of_pattern)

       
        x0 = cx - dot_size // 2
        y0 = cy - dot_size // 2

        x1 = x0 + dot_size
        y1 = y0 + dot_size

      
        if 0 <= x0 < w and 0 <= y0 < h:
            imgArray[y0:y1, x0:x1] = 255

img = Image.fromarray(imgArray)

img.save(
    f"DOE_dot_pattern_{size_of_pattern}x{size_of_pattern}_"
    f"{round(2*np.tan(np.deg2rad(30))*distance,2)}m_x_"
    f"{round(2*np.tan(np.deg2rad(22.5))*distance,2)}m_"
    f"{w}x"
    f"{h}_"
    f"{dot_size}.png"
)
img.show()
