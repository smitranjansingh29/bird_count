🐔 Bird Counting & Weight Estimation from Poultry CCTV Video

Prototype ML System | Detection • Tracking • Analytics • API

1. Problem Overview

This project implements a computer-vision based analytics pipeline for fixed-camera poultry CCTV footage.
Given a video input, the system automatically:

Detects birds frame-by-frame

Tracks individual birds over time with stable IDs

Counts birds over time without double counting

Estimates bird weight using a video-based proxy

Produces annotated visual artifacts

Exposes everything via a FastAPI inference service

The solution is designed as a production-style prototype, emphasizing correctness, robustness, and clear assumptions rather than model training from scratch.

2. Key Features

✅ Accurate bird counting using detection + multi-object tracking

✅ Occlusion-aware tracking using ByteTrack

✅ No double counting via track lifecycle management

✅ Weight estimation using visual proxies (no ground truth required)

✅ Annotated output video with bounding boxes, IDs, and live count

✅ FastAPI service for easy integration

✅ Configurable inference (FPS sampling, confidence thresholds)

3. System Architecture
CCTV Video
   ↓
Frame Sampling (FPS reduction)
   ↓
Bird Detection (YOLOv8)
   ↓
Multi-Object Tracking (ByteTrack)
   ↓
Counting Logic (Track-based)
   ↓
Weight Estimation (Visual Proxy)
   ↓
Annotated Video + JSON Analytics
   ↓
FastAPI Response

4. Detection & Tracking
Bird Detection

Model: YOLOv8 (pretrained)

Reason: Strong real-time performance, robust generalization

Output: Bounding boxes + confidence scores

Tracking

Tracker: ByteTrack

Why ByteTrack?

Maintains IDs through short occlusions

Handles dense scenes well

Avoids appearance embedding overhead

Tracking Signal: IoU + motion continuity

5. Bird Counting Methodology
Counting Rule

Bird count at time T = number of unique active track IDs at T

Double Counting Prevention

Tracks must persist for N consecutive frames before being counted

Short-lived detections are ignored

Track IDs are counted once per lifecycle

Occlusion Handling

ByteTrack keeps tracks alive during short occlusions

Track buffer allows re-association after temporary disappearance

ID Switch Mitigation

IoU-based matching

Track age filtering

Minimum visibility duration constraint

6. Weight Estimation Strategy
Challenge

True bird weight labels are not available in the video.

Solution

A Relative Weight Index (RWI) is computed from visual features.

Per-Bird Weight Proxy
weight_index = √(bounding_box_area) × perspective_factor


Where:

Bounding box area approximates body volume

Perspective factor compensates for depth distortion in fixed cameras

Aggregate Metrics

Average bird weight index

Total flock weight index

7. Converting Weight Index → Grams

To obtain real-world weight in grams, the following are required:

Camera calibration

Pixel-to-centimeter mapping

Small labeled dataset

(Bounding box area, real bird weight)

Regression model

weight_grams = a × area_cm² + b


Once calibrated, the proxy can be replaced with true weight predictions.

8. API Specification
Health Check
GET /health


Response

{ "status": "OK" }

Analyze Video
POST /analyze_video
Content-Type: multipart/form-data


Parameters

Name	Type	Description
video	file	CCTV video
fps_sample	int	Frames per second to process (default: 5)
conf_thresh	float	Detection confidence threshold

Response Includes

Time-series bird counts

Sample tracking data

Weight estimates (relative index)

Generated artifact paths

9. Output Artifacts

📹 Annotated video

Bounding boxes

Track IDs

Live bird count overlay

📄 JSON analytics output

Counts over time

Weight estimates

Metadata

10. Project Structure
bird_cctv_analysis/
├── app/                  # FastAPI application
│   ├── main.py
│   ├── detector.py
│   ├── tracker.py
│   ├── counter.py
│   ├── weight.py
│   └── video_utils.py
├── models/               # YOLO weights
├── outputs/              # Generated artifacts
├── sample_videos/        # Input samples
├── requirements.txt
└── README.md

11. Setup Instructions
Environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

Download YOLO Model
mkdir models
wget https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt -P models/

12. Running the API
uvicorn app.main:app --reload

13. Example API Call
curl -X POST http://localhost:8000/analyze_video \
  -F "video=@sample_videos/poultry_sample.mp4" \
  -F "fps_sample=5"

14. Design Choices & Trade-offs

Pretrained models used to stay within timebox

FPS sampling improves throughput with minimal accuracy loss

Weight estimation uses interpretable visual proxy

ByteTrack chosen over DeepSORT for speed and robustness

15. Limitations & Future Improvements

Requires calibration for real-world weight estimation

Extreme occlusions may still cause ID switches

Breed-specific weight modeling not included

Possible Extensions

ROI-based zone counting

Growth trend analytics

Weight confidence intervals

Camera auto-calibration

16. Summary

This project demonstrates a practical, scalable approach to poultry video analytics, combining modern detection, tracking, and estimation techniques with clear engineering assumptions and production-ready APIs.

Author: ML Engineering Prototype
Purpose: Technical Evaluation / Take-Home Assignment