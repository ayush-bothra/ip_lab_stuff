import numpy as np

def padding(img, kernel):
    # pads with 0s
    h, w = kernel.shape
    ph, pw = h // 2, w // 2
    pad_img = np.pad(img, ((ph,ph), (pw,pw)), mode='constant', constant_values=0)
    return pad_img

def erode(img, kernel):
    # binarizes the img
    pad_img = padding(img, kernel)
    out = np.zeros_like(img)
    h, w = img.shape
    ph, pw = kernel.shape
    for i in range(h):
        for j in range(w):
            region = pad_img[i:i+ph, j:j+pw]
            if np.array_equal(region & kernel, kernel):
                out[i,j] = 1
    return out

def dilate(img, kernel):
    pad_img = padding(img, kernel)
    out = np.zeros_like(img)
    h, w = img.shape
    ph, pw = kernel.shape
    for i in range(h):
        for j in range(w):
            region = pad_img[i:i+ph, j:j+pw]
            if np.any(region & kernel):
                out[i,j] = 1
    return out

def neighbors(x, y, img):
    """returns the neighbors of img from 8 dirs

    Args:
        x (int): x coord
        y (int): y coord
        img (Matlike): the img
    """
    return [
        int(img[x-1, y]),   # P2
        int(img[x-1, y+1]), # P3
        int(img[x,   y+1]), # P4
        int(img[x+1, y+1]), # P5
        int(img[x+1, y]),   # P6
        int(img[x+1, y-1]), # P7
        int(img[x,   y-1]), # P8
        int(img[x-1, y-1])  # P9
    ]

    
def transitions(neigh):
    """count the number of flips from 0 to 1 in the bin array

    Args:
        neigh (NDArray): binary array of 0s and 1s showing the background and foreground of img
    """
    n = neigh + [neigh[0]]
    cnt = 0
    for i in range(len(n)-1):
        if n[i] == 0 and n[i+1] == 1:
            cnt += 1
    return cnt

def zhang_suen_thinning(img):
    regions = (img > 0).astype(np.uint8).copy()
    changed = True
    
    while changed:
        changed = False
        r, c = regions.shape
        to_remove = []
        
        for x in range(1, r-1):
            for y in range(1, c-1):
                P = regions[x, y]
                if P != 1: # background
                    continue
                neigh = neighbors(x, y, regions)
                B = sum(neigh) # count of 1s
                A = transitions(neigh)
                if 2 <= B <= 6 and A == 1 and \
                    neigh[0] * neigh[2] * neigh[4] == 0 and \
                    neigh[2] * neigh[4] * neigh[6] == 0:
                        to_remove.append((x, y))
        if not to_remove:
            changed = False
        else:
            changed = True
            for x,y in to_remove:
                regions[x,y] = 0
        
        if not changed:
            break
        
        to_remove = []
        for x in range(1, r-1):
            for y in range(1, c-1):
                P = regions[x, y]
                if P != 1:
                    continue
                neigh = neighbors(x, y, regions)
                B = sum(neigh)
                A = transitions(neigh)
                
                if 2 <= B <= 6 and A == 1 and \
                    neigh[0] * neigh[2] * neigh[6] == 0 and \
                    neigh[0] * neigh[4] * neigh[6] == 0:
                        to_remove.append((x, y))
        
        if not to_remove:
            changed = False
        else: 
            changed = True
            for x,y in to_remove:
                regions[x, y] = 0
        
        if not changed: break
    return regions

def connected_comps(img):
    """assigns a label to each connected comp

    Args:
        img (Matlike): the original img

    Returns:
        labels, label: the new img with labels for the connected comps
        and the number of comps

    Yields:
        tuple : for the neighbor generation
    """
    label = 1
    labels = np.zeros_like(img, dtype=int)
    r, c = img.shape
    
    def neighbors(x, y):
        # this is now a generator, saving space, nothing crazy
        for dx, dy in [(-1,0), (0,1), (1,0), (0,-1)]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < r and 0 <= ny < c:
                yield nx, ny
                
    for i in range(r):
        for j in range(c):
            if img[i, j] == 1 and labels[i, j] == 0:
                queue = [(i,j)]
                labels[i,j] = label
                
                while queue:
                    x, y = queue.pop(0)
                    for nx, ny in neighbors(x, y):
                        if img[nx, ny] == 1 and labels[nx, ny] == 0:
                            labels[nx, ny] = label
                            queue.append((nx, ny))
                label += 1
    return labels, label-1

def remove_smalls(img, min_size=50):
    labels, num_labels = connected_comps(img)
    out = np.zeros_like(img, dtype=np.uint8)
    
    for i in range(1, num_labels+1):
        component = (labels == i)
        if sum(component) >= min_size:
            out[component] = 1
    return out

def boundary(img, kernel):
    img = (img > 0).astype(np.uint8)
    eroded_img = erode(img, kernel)
    n_img = img - eroded_img
    return n_img