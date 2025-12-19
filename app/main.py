from fastapi import FastAPI, UploadFile, File
import cv2, os, json, tempfile
from app.detector import BirdDetector
from app.tracker import BirdTracker
from app.counter import BirdCounter
from app.weight import estimate_weight_index
from app.video_utils import draw_annotations

app = FastAPI()

@app.get("/health")
def health():
    return {"status": "OK"}

@app.post("/analyze_video")
def analyze_video(video: UploadFile = File(...), fps_sample: int = 5, conf_thresh: float = 0.4):
    temp_path = tempfile.NamedTemporaryFile(delete=False).name
    with open(temp_path, "wb") as f:
        f.write(video.file.read())

    cap = cv2.VideoCapture(temp_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width, height = int(cap.get(3)), int(cap.get(4))

    os.makedirs("outputs", exist_ok=True)
    out_path = "outputs/annotated_video.mp4"
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    detector = BirdDetector("models/yolov8n.pt", conf_thresh)
    tracker = BirdTracker(fps)
    counter = BirdCounter()

    counts, weight_map = [], {}
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % max(1, int(fps / fps_sample)) != 0:
            frame_idx += 1
            continue

        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame.shape)
        count = counter.update(tracks)

        timestamp = frame_idx / fps
        counts.append({"timestamp": round(timestamp,2), "count": count})

        for t in tracks:
            weight_map[t["track_id"]] = estimate_weight_index(t["bbox"], height)

        frame = draw_annotations(frame, tracks, count)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    response = {
        "counts": counts,
        "tracks_sample": tracks[:5] if tracks else [],
        "weight_estimates": {
            "unit": "relative_index",
            "per_bird": [{"track_id": k, "weight_index": v, "confidence": 0.8} for k,v in weight_map.items()],
            "aggregate": {
                "avg_index": round(sum(weight_map.values())/max(1,len(weight_map)),2),
                "total_index": round(sum(weight_map.values()),2)
            }
        },
        "artifacts": {"annotated_video": out_path}
    }

    with open("outputs/sample_response.json","w") as f:
        json.dump(response,f,indent=2)

    return response
