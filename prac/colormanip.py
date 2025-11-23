import numpy as np

def bgr_to_rgb(img):
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("note, want HxWx3 type img")
    out = arr[ :, :, ::-1].copy()
    return out

def bgr_to_gray(img):
    arr = np.array(img)
    gray = np.asarray(img)
    if arr.ndim == 3:
        B = arr[..., 0].astype(np.float32)
        G = arr[..., 1].astype(np.float32)
        R = arr[..., 2].astype(np.float32)
        gray = 0.114 * B + 0.587 * G + 0.299 * R
    elif arr.ndim == 2:
        gray = arr.astype(np.float32)
    return np.clip(gray + 0.5, 0, 255).astype(np.float32)

def resize(img, dst_size):
    src = np.asarray(img)
    new_w,new_h = dst_size
    h, w, c = src.shape
    scale_x, scale_y = 0, 0
    if new_h == h and new_w == w:
        out = src.copy()
    else:
        if new_w > 1:
            scale_x = (w - 1)/(new_w - 1)
        else:
            scale_x = 0
        
        if new_h > 1:
            scale_y = (h - 1)/(new_h - 1)
        else:
            scale_y = 0
            
    out = np.empty((new_h, new_w, c), dtype=np.float32)
    for j in range(new_h):
        sy = j * scale_y
        y0 = int(np.floor(sy))
        y1 = min(y0 + 1, h - 1)
        wy = sy - y0
        for i in range(new_w):
            sx = i * scale_x
            x0 = int(np.floor(sx))
            x1 = min(x0 + 1, w - 1)
            wx = sx - x0
            
            top_l = src[y0, x0]
            top_r = src[y0, x1]
            bottom_l = src[y1, x0]
            bottom_r = src[y1, x1]
            
            top = top_l * (1 - wx) + top_r * wx
            bottom = bottom_l * (1 - wx) + bottom_r * wx
            val = top * (1 - wy) + bottom * wy
            out[i,j] = val
    out2 = out
    if np.issubdtype(np.asarray(img).dtype, np.integer):
        return np.clip(out2 + 0.5, 0, 255).astype(np.uint8)
    else:
        return out2
    
def rotate_clckwise_90(img):
    arr = np.asarray(img)
    if arr.ndim == 2:
        return arr.T[:, ::-1].copy()
    else:
        return arr.transpose(1, 0, 2)[:, ::-1, :].copy()
    
def flip_horizontal(img):
    arr = np.asarray(img)
    return arr[:, ::-1].copy()

def convert_scale_abs(img, alpha=1.0, beta=0):
    arr = np.asarray(img).astype(np.float32)
    scaled = arr * float(alpha) + float(beta)
    return np.clip(scaled + 0.5, 0, 255).astype(np.uint8)


