import numpy as np
import cv2

def mean(kernel_size, img):
    ph = pw = kernel_size // 2
    h, w = img.shape
    n_img = np.zeros_like(img)
    img = np.pad(img, ((ph, ph), (pw, pw)), mode='reflect')
    for i in range(h):
        for j in range(w):
            n_img[i, j] = np.mean(img[i: i + kernel_size, j: j + kernel_size])
    return n_img

def median(kernel_size, img):
    ph = pw = kernel_size // 2
    h, w = img.shape
    n_img = np.zeros_like(img)
    img = np.pad(img, ((ph,ph), (pw,pw)), mode='reflect')
    for i in range(h):
        for j in range(w):
            n_img[i, j] = np.median(img[i: i+kernel_size, j: j+kernel_size])
    return n_img

def convolve(kernel, img):
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    h, w = img.shape
    n_img = np.zeros_like(img, dtype=int)
    img = np.pad(img, ((ph,ph), (pw,pw)), mode='reflect')
    for i in range(h):
        for j in range(w):
            n_img[i, j] = np.sum(kernel * img[i: i + kh, j: j + kw])
    return n_img
            
def prewitt(img, thres):
    kernel_x = [[1, 1, 1],
                [0, 0, 0],
                [-1, -1, -1]]
    kernel_y = [[-1, 0, 1],
                [-1, 0, 1],
                [-1, 0, 1]]
    img_x = convolve(kernel_x, img)
    img_y = convolve(kernel_y, img)
    
    g = np.sqrt(img_x ** 2 + img_y ** 2)
    g = (g / g.max()) * 255
    edges = np.zeros_like(img)
    if thres is not None:
        edges = np.where(g > thres, 255, 0)
    return edges