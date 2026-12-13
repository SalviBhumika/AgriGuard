# AgriGuard architecture

## End-to-end perception and simulated spraying flow

```mermaid
flowchart LR
    A[Field RGB camera image] --> B[Resize to 512 x 512]
    B --> C[RGB normalization<br/>ImageNet mean and std]
    C --> D[U-Net + ResNet34<br/>PyTorch segmentation model]
    D --> E[3-class logits]
    E --> F[Softmax probabilities]
    F --> G[Pixel-wise class prediction<br/>Background / Crop / Weed]
    F --> H[Weed confidence threshold]
    G --> I[Crop safety buffer]
    H --> J[Confidence-aware weed candidates]
    I --> K[Spraying simulator]
    J --> K
    K --> L[Spray mask]
    K --> M[No-spray mask]
    K --> N[Reinspection mask]
    L --> O[Visual report / simulated action]
    M --> O
    N --> O
    D --> P[PyTorch checkpoint]
    P --> Q[ONNX export]
    Q --> R[ONNX Runtime<br/>CPU or supported edge provider]
    R --> S[Edge inference benchmark]
    O --> T[FastAPI inference service]
    T --> U[Health / readiness / Prometheus metrics]
    T --> V[JSONL inference events]
    W[Training manifest + config + Git revision] --> X[Experiment metadata and hashes]
    X --> Y[Run history / checkpoints / events]
```

## Component responsibilities

| Component | Implementation | Responsibility |
|---|---|---|
| Input and preprocessing | `src/data/`, `src/inference/predict.py` | RGB loading, resizing and ImageNet normalisation |
| Segmentation model | `src/models/build.py` | U-Net with ResNet34 encoder; three semantic classes |
| Model training | `src/training/train.py` | CE + Dice loss, AdamW, cosine scheduling, AMP and resumable checkpoints |
| Evaluation | `src/evaluation/` | Confusion matrix, pixel accuracy, class IoU, weed precision/recall/F1 |
| Deployment | `src/deployment/api.py` | FastAPI prediction endpoint, readiness and health |
| Edge inference | `src/deployment/export_onnx.py`, `onnx_runtime.py` | ONNX export and ONNX Runtime execution |
| Spraying decision simulation | `src/robotics/spraying_simulator.py` | Weed confidence threshold, crop buffer, spray/no-spray/reinspection masks |
| Coordinate mapping | `src/robotics/coordinate_mapping.py` | Image-to-ground homography utility |
| Monitoring | `src/deployment/monitoring.py` | Request/error counts, latency and predicted weed-area telemetry |
| Experiment provenance | `src/training/experiment_tracking.py` | Source revision, environment, manifest hashes and JSONL lifecycle events |

## Spraying simulator logic

1. The segmentation model predicts background, crop and weed probabilities for every pixel.
2. A weed candidate is accepted when the weed probability is at least the configured confidence threshold (default 0.80).
3. Predicted crop pixels are expanded by a configurable pixel buffer (default 3 pixels).
4. Candidate spray pixels inside the crop buffer are excluded.
5. Pixels designated uncertain by an uncertainty input are routed to reinspection; uncertain regions are not sprayed.
6. Remaining accepted weed pixels form the simulated spray mask. All other pixels are no-spray.

The current visual demo uses the prediction confidence threshold and crop safety buffer. It does not connect to a nozzle, robot, camera stream, RTK/GNSS system or actuator. The crop buffer is in image pixels and has not been calibrated to physical ground distance.

## Evaluation and safety notes

- Training/validation metrics are dataset-level pixel metrics; visual overlays are qualitative.
- A validation-set video is a demonstration artifact, not a test-set benchmark.
- The simulator is a software decision aid, not a validated pesticide application controller.
- Before field use, validate calibration, latency, camera-to-ground mapping, nozzle timing, actuator feedback, crop-clearance interlocks, fail-safe behaviour and applicable agronomic/safety requirements.
