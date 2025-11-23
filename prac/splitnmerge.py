import numpy as np
import cv2

def is_homogenous(region, thres):
    return np.var(region) < thres

def split(img, x, y, size, thres, regions):
    region = img[x: x + size, y: y + size]
    if size <= 1 or is_homogenous(region, thres):
        regions.append((x, y, size))
        return
    
    half = size // 2
    split(img, x + half, y + half, half, thres, regions)
    split(img, x, y + half, half, thres, regions)
    split(img, x + half, y, half, thres, regions)
    split(img, x, y, half, thres, regions)
    
def get_region_mean(img, region):
    x, y, size = region
    return np.mean(img[x: x+size, y: y+size])

def are_adj(region1, region2):
    x1, y1, size1 = region1
    x2, y2, size2 = region2
    
    if size1 != size2:
        return False
    
    if ((x1 == x2 and abs(y1 - y2) == size1)
    or (y1 == y2 and abs(x1 - x2) == size1)):
        return True
    
def merge_regions(img, regions, thres):
    merged = regions.copy() # intial regions existing, will reduce
    changed = True
    
    while changed:
        changed = False # to see if merged changed
        new_regions = [] # merged regions 
        visited = set() # a simple visited set
        
        for i in range(len(merged)):
            if i in visited: continue
            
            region1 = merged[i]
            mean1 = get_region_mean(img, region1)
            merged_this_rnd = False
            
            # check with every other value
            for j in range(i + 1, len(merged)):
                if j in visited: continue
                
                region2 = merged[j]
                mean2 = get_region_mean(img, region2)
                
                if are_adj(region1, region2):
                    if abs(mean1 - mean2) < thres:
                        x1, y1, size1 = region1
                        x2, y2, size2 = region2
                        
                        if x1 == x2:
                            new_regions.append((x1, min(y1, y2), size1 + size2)) # min since we want starting y
                        else:
                            new_regions.append((min(x1, x2), y1, size1 + size2))
                        visited.add(j)
                        merged_this_rnd = True
                        changed = True
                        break
            if not merged_this_rnd:
                new_regions.append(region1)
        merged = new_regions
    return merged

def main():
    img = cv2.imread("", cv2.IMREAD_GRAYSCALE)
    if img is None: return
    size = 2**int(np.floor(np.log(min(img.shape))))
    img = img[:size, :size]
    
    thres_var = 500
    thres_mean = 10
    regions = []
    
    split(img, 0, 0, size, thres_var, regions)
    merge_regions(img, regions, thres_mean)
                