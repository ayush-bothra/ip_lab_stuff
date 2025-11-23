import numpy as np
import cv2

def power2(x):
    return (x & (x - 1)) == 0 and x > 0

def fftshift(arr):
    m, n = arr.shape
    half_m, half_n = (m) // 2, (n) // 2
    shifted = np.zeros_like(arr)
    
    shifted[:half_m, :half_n] = arr[half_m:, half_n:]
    shifted[half_m:, half_n:] = arr[:half_m, :half_n]
    shifted[half_m:, :half_n] = arr[:half_m, half_n:]
    shifted[:half_m, half_n:] = arr[half_m:, :half_n]
    return shifted

def ifftshift(arr):
    m, n = arr.shape
    half_m, half_n = (m) // 2, (n) // 2
    org = np.zeros_like(arr)
    
    org[:m - half_m, :n - half_n] = arr[half_m:, half_n:]
    org[m - half_m:, n - half_n:] = arr[:half_m, :half_n]
    org[m - half_m:, :n - half_n] = arr[:half_m, half_n:]
    org[:m - half_m, n - half_n:] = arr[half_m:, :half_n]
    return org

def fft_1d(x):
    N = len(x)
    if N <= 1: return x
    if not power2(N):
        raise ValueError("note, value must be a power of 2")
    
    even = fft_1d(x[::2])
    odd = fft_1d(x[1::2])
    T = [np.exp(-2j * np.pi * k / N) * odd[k] for k in range(N // 2)] # type: ignore
    return [even[k] + T[k] for k in range(N // 2)] + [even[k] - T[k] for k in range(N // 2)]

def fft_2d(img):
    img = img.astype(np.complex128)
    rows_fft = np.array([fft_1d(row) for row in img], dtype=complex)
    cols_fft = np.array([fft_1d(cols) for cols in rows_fft.T], dtype=complex).T
    return cols_fft

def ifft_1d(x):
    N = len(x)
    if N <= 1: return x
    if N % 2 != 0:
        raise ValueError("note, value should be a power of 2")
    
    even = ifft_1d(x[::2])
    odd = ifft_1d(x[1::2])
    T = [np.exp(2j * np.pi * k / N) * odd[k] for k in range(N // 2)] # type: ignore
    return [(even[k] + T[k]) / 2 for k in range(N // 2)] + [(even[k] - T[k]) / 2 for k in range(N // 2)]

def ifft_2d(img):
    irows_fft = np.array([ifft_1d(row) for row in img], dtype=np.complex128)
    icols_fft = np.array([ifft_1d(cols) for cols in irows_fft.T], dtype=np.complex128).T
    return icols_fft.real

def gaussian_low_pass(shape, sig):
    r, c = shape
    hr , hc = r // 2, c // 2
    
    """ the arange creates a array with fixed intervals
    so in the case of u if r == 5 stepsize being 1 default
    u = [0,1,2,3,4]
    after subbing hr == 5 // 2 = 2
    we get u = [-2,-1,0,1,2] which is what we want
    then the meshgrid simply creates 2 2d matrices of the form
    [[-2]*rows,
     [-1]*rows..] and in case of v it is [[-2,-1,0,1,2] * rows]
    """
    u = np.arange(r) - hr
    v = np.arange(c) - hc
    U, V = np.meshgrid(u, v, indexing='ij')
    D2 = U ** 2 + V ** 2
    H = np.exp(-D2 / (2 * sig * sig))
    return H.astype(np.float32)

def gaussian_high_pass(shape, sig):
    H = gaussian_low_pass(shape, sig)
    L = 1 - H
    return L.astype(np.float32)
    
""" whole procedure is:
    img = cv2.imread() take in grayscale
    fft_img = fft_2d(img)
    shift_img = fft_shift(fft_img)
    glpf = gaussian_low_pass(shift_img.shape, sig) def 5, till 20 or higher
    freq_img = shift_img * glpf
    shift_n_img = ifft_shift(n_img)
    n_img = ifft_2d(freq_img)
    cv2.imwrite or cv2.imshow the new img
"""