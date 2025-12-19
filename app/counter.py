class BirdCounter:
    def __init__(self, min_frames=5):
        self.track_frames = {}
        self.min_frames = min_frames

    def update(self, tracks):
        valid = []
        for t in tracks:
            tid = t["track_id"]
            self.track_frames[tid] = self.track_frames.get(tid,0)+1
            if self.track_frames[tid] >= self.min_frames:
                valid.append(tid)
        return len(set(valid))
