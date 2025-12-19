import math

def estimate_weight_index(bbox, frame_h):
    x1,y1,x2,y2 = bbox
    area = (x2-x1)*(y2-y1)
    y_center = (y1+y2)/2
    factor = 1/max(0.2,y_center/frame_h)
    return round(math.sqrt(area)*factor,3)
