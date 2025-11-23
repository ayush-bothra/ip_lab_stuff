import numpy as np
import cv2
import matplotlib.pyplot as plt

def ret_freq(img):
    img = img.astype(np.uint8)
    freq = [0]*256
    h, w = img.shape
    for i in range(h):
        for j in range(w):
            freq[img[i,j]] += 1
    return freq

def histogram_eqn(img):
    if img.nidm == 3:
        h, w, _ = img.shape
    else:
        h, w = img.shape
    ttl = h * w
    img = img.astype(np.uint8)
    freq = ret_freq(img)
    cumsum = 0
    cdf = [0] + [cumsum + fq for fq in freq]
    fmin = np.min(cdf)
    mapping = np.zeros(256)
    for i in range(256):
        mapping[i] = ((cdf[i] - fmin) 
                      / (ttl - fmin)) * 255
    res = mapping[img]
    return np.clip(res, 0, 255).astype(np.uint8)

def rgb_to_hsi(rgb):
    r,g,b = rgb / 255.0
    i = (r+g+b) / 3
    if i != 0:
        s = 1 - min(r,g,b)/i
    else:
        s = 0
    h_numer = 1/2 * ((r - g) + (r - b))
    h_denom = np.sqrt((r-g) ** 2 + (r-b) * (g-b)) + 1e-14
    h = np.degrees(np.arccos(h_numer / h_denom))
    if b > g:
        h = 360.0 - h
    return np.array([h, s, i])

def hsi_to_rgb(hsi):
    h, s, i = hsi
    o_h = h
    if 120 <= h < 240:
        h -= 120
    elif 240 <= h < 360:
        h -= 240
    
    h = np.radians(h)
    x = i * (1 - s)
    y = i * (1 + s*np.cos(h) / 
            (np.cos((np.pi / 3)-h) + 1e-14))
    z = 3 * i - (x + y)
    r,g,b = 0,0,0
    if 0 <= o_h < 120:
        b,r,g = x,y,z
    elif 120 <= o_h < 240:
        r,g,b = x,y,z
    elif 240 <= o_h < 360:
        g,b,r = x,y,z
    res = np.array([r,g,b]) * 255
    return np.clip(res, 0, 255).astype(np.uint8)

def clr_hist_eqn(img):
    h,w = img.shape
    hsi_img = np.zeros((h,w,3), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            hsi_img[i,j] = rgb_to_hsi(img[i,j])
    # extracts the third channel and rescale to 255
    hsi_img = hsi_img[:,:,2] * 255
    original_hist = ret_freq(hsi_img[:,:,2])
    equalized_intensity = histogram_eqn(hsi_img[:,:,2])
    equalized_hist = ret_freq(equalized_intensity)
    
    hsi_img[:,:,2] = equalized_intensity / 255.0
    res = np.zeros((h,w,3), dtype=np.float32)
    for i in range(h):
        for j in range(w):
            res[i,j] = hsi_to_rgb(hsi_img[i,j])
    return res, original_hist, equalized_hist

