from ultralytics.trackers.byte_tracker import BYTETracker

class BirdTracker:
    def __init__(self, fps):
        self.tracker = BYTETracker(track_thresh=0.5, track_buffer=30, match_thresh=0.8, frame_rate=fps)

    def update(self, detections, frame_shape):
        if len(detections) == 0:
            return []
        tracks = self.tracker.update(detections, frame_shape, frame_shape)
        return [{"track_id":t.track_id,"bbox":list(map(int,t.tlbr)),"confidence":float(t.score)} for t in tracks]
