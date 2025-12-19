import cv2

def draw_annotations(frame, tracks, count):
    for t in tracks:
        x1,y1,x2,y2 = t["bbox"]
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame,f"ID {t['track_id']}",(x1,y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    cv2.putText(frame,f"Count: {count}",(20,40),
                cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,0,255),2)
    return frame
