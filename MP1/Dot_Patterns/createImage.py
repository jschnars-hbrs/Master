from PIL import Image 
import numpy as np 


w, h = 60,45 
distance = 1 #m 
size_of_pattern = 10
imgArray = np.zeros((h, w), dtype=np.uint8) 




for i in range(size_of_pattern): 
    for j in range(size_of_pattern): 

            cx = int((j+0.5)*w/size_of_pattern)
            cy = int((i+0.5)*h/size_of_pattern)
            if cx<w and cy<h:
                imgArray[cy][cx] = 255
            #if(j/size_of_pattern<=h//size_of_pattern and j!=0):
            #    imgArray[j][i] = 255 

            
       
        
        


img = Image.fromarray(imgArray)  
degToRad= np.pi/180
img.save(f"DOE_dot_pattern_{size_of_pattern}x{size_of_pattern}_{round(np.tan(60*degToRad)*distance,2)}m_x_{round(np.tan(45*degToRad)*distance,2)}.png")
img.show()   