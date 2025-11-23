import numpy as np
import cv2 
# import matplotlib.pyplot as plt

""" steps for manual watershed
1. take the image and grayscale
2. smoothen the image (1,h-1 to 1,w-1) using mean filters
3. find the minimae in a 3x3 grid and store in a different matrix
4. the minimae shld be smallest values and also within a certain thres
5. create a new labels grid, initialize with -1s, 
6. use the minimae to store the labels at those coords
7. for each intensity from 0 to 255 get these indxs 
check if their neighbors, see if all give the same label
do this only if label is -1 (unkwn)
8. mark as basin if set size is bigger than 1
9. finally return the image with the basins colored blue / any other color
"""
def input_and_preprocess(imgpath):
    gray = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
    if gray == None:
        print("error, no image")
        return
    smoothen = np.zeros_like(gray)
    h, w = gray.shape
    for x in range(1, h - 1):
        for y in range(1, w - 1):
            smoothen[x, y] = np.mean(gray[x -1 : x + 2, y - 1 : y + 2]) # type: ignore
    return smoothen

def find_local_minima(img, threshold=20):
    h, w = img.shape
    minima = np.zeros_like(img, dtype=bool)
    threshold_val = np.percentile(img, threshold)
    for x in range(1,h - 1):
        for y in range(1,w - 1):
            patch = img[x - 1: x + 2, y - 1: y + 2]
            if img[x, y] == patch.min() and img[x, y] <= threshold_val:
                minima[x, y] = True
    return minima

def manual_watershed(img, threshold=20):
    h, w = img.shape
    ws_label = -1 * np.ones((h, w), dtype=int)
    minima = find_local_minima(img, threshold)
    coords = np.argwhere(minima)
    label = 1
    for x, y in coords:
        ws_label[x, y] = label
        label += 1
    
    dirs = [(-1,0), (1,0), (0,-1), (0,1), (-1,-1), (1,-1), (1,1)]
    
    for intensity in range(256):
        indices = np.argwhere(img == intensity)
        for x, y in indices:
            if ws_label[x, y] == -1:
                neighbor_labels = set()
                for dx, dy in dirs:
                    nx, ny = dx + x, dy + y
                    if 0 <= nx < h and 0 <= ny < w and ws_label[nx, ny] > 0:
                        neighbor_labels.add(ws_label[nx, ny])
                
                if len(neighbor_labels) == 1:
                    ws_label[x, y] = neighbor_labels.pop() # all water coming from same label
                elif len(neighbor_labels) > 1:
                    ws_label[x, y] = 0 # boundary, if there are other labels as well
    
    output = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    output[ws_label==0] = [255,0,0] # assigning blue color to the places that are basins
    return output, ws_label, img, minima

def main():
    imgpath = ""
    img = input_and_preprocess(imgpath)
    ws_img, ws_label, _, _ = manual_watershed(img)
    print("done")
    # plt.savefig("watershed_img", ws_img)