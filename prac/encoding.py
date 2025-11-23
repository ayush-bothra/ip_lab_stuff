import numpy as np
import cv2
import heapq

def prob_intervals(probs):
    ranges = {}
    low = 0.0
    for symb, prob in probs:
        high = low + prob
        ranges[symb] = (low, high)
        low = high
    return ranges

def encode(data):
    uniques = {}
    h,w = data.shape
    for i in range(h):
        for j in range(w):
            uniques[data[i,j]] += 1
    ttl = len(data)
    probs = {int(symb) : cnt/ttl for symb,cnt in uniques.items()}
    ranges = prob_intervals(probs)
    
    low,high = 0.0,1.0
    for i in range(h):
        for j in range(w):
            symblow, symbhigh = ranges[data[i,j]]
            rw = high - low
            high = low + rw * symbhigh # high first
            low = low + rw * symblow
    return (low + high) / 2, ranges

def decode(code, length, ranges):
    low,high = 0.0,1.0
    
    data = []
    for _ in range(length):
        rw = high - low
        scaled = (code - low) / (rw + 1e-15)
        for symb, (symblow, symbhigh) in ranges.items():
            if symblow <= scaled < symbhigh:
                data.append(symb)
                high = low + rw * symbhigh
                low = low + rw * symblow
    return data

def img_encode(img, chunk_size=12):
    encoded = []
    data = [x for row in img for x in row]
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i+chunk_size]
        code, ranges = encode(chunk)
        encoded.append((code, len(chunk), ranges))
    return encoded

def img_decode(encoded, h, w):
    data = []
    for code, length, ranges in encoded:
        chunk_data = decode(code, length, ranges)
        data.extend(chunk_data)
    img = np.array(data, dtype=np.uint8).reshape(h, w)
    return img    

def read_img(imgpath):
    img = cv2.imread(imgpath, cv2.IMREAD_GRAYSCALE)
    if img is None: return []
    return img, img.shape[0], img.shape[1]

def arithmetic(imgpath, chunk_size=12):
    img, h, w = read_img(imgpath)
    encoded = img_encode(img, chunk_size)
    d_img = img_decode(encoded, h, w)
    return np.array_equal(img, d_img)


class Node:
    def __init__(self, freq, left=None, right=None, data=None):
        self.left = left
        self.right = right
        self.data = data
        self.freq = freq
    
    def __lt__(self, other):
        return self.freq < other.freq
    
def get_freqs(img):
    data = [x for rows in img for x in rows]
    freq = [0]*256
    for it in data:
        freq[it] += 1

    return freq
        

def build_tree(freq):
    freqs = []
    for symb, cnt in enumerate(freq):
        heapq.heappush(freqs, Node(cnt, data=symb))
    while len(freqs) > 1:
        left_n = heapq.heappop(freqs)
        right_n = heapq.heappop(freqs)
        
        node = Node(left_n.freq + right_n.freq,
                    left_n, right_n)
        heapq.heappush(freqs, node)
    return freqs[0]

def encoded(root, codes, revcode, string=""):
    if not root.left and not root.right:
        codes[root.data] = string
        revcode[string] = root.data
        return codes, revcode
    
    encoded(root.left, codes, revcode, string + '0')
    encoded(root.right, codes, revcode, string + '1')
    return codes, revcode
    
def compression(freq, codes):
    old_size, new_size = 0, 0
    for it in range(freq):
        old_size += freq[it] * 8
        new_size += freq[it] * codes[it]
    return old_size / new_size

def compress(img, codes):
    bitstream = []
    for pxl in img.flatten():
        bitstream.append(codes[pxl])
    return "".join(bitstream)

def decompress(bitstream, revcode, h, w):
    result = []
    temp = ""
    
    for bit in bitstream:
        temp += bit
        if temp in revcode:
            result.append(revcode[temp])
            temp = ""
    return np.array(result).reshape((h,w))