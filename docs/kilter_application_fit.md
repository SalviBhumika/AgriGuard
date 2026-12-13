# AgriGuard: relevance to Kilter's Machine Learning Engineer role

## What Kilter is building

Kilter describes the AX-1 as an autonomous agricultural robot that uses camera-based AI perception to distinguish weeds from crops, then applies targeted micro-droplets through its Single Drop Technology. Its current Machine Learning Engineer role describes work spanning model development and evaluation, real-world field data, robustness to crop/lighting/weather variation, deployment into robotic software, field monitoring, experimentation and engineering practices.

Sources:
- Kilter Machine Learning Engineer role: https://career.kiltersystems.com/jobs/8505933-machine-learning-engineer
- Kilter careers and AX-1 overview: https://career.kiltersystems.com/
- Kilter AX-1 product overview: https://www.kiltersystems.com/

## Transferable AgriGuard evidence

| Kilter workflow | AgriGuard evidence | Current evidence level |
|---|---|---|
| Weed/crop perception | Three-class U-Net + ResNet34 semantic segmentation on PhenoBench | Trained and evaluated |
| Model evaluation | mIoU, per-class IoU, weed precision/recall/F1 and confusion-matrix analysis | Measured on validation data |
| Perception-to-action logic | Confidence-thresholded weed candidate mask, crop safety buffer and spray/no-spray/reinspection masks | Software simulation implemented; visual demo generator added |
| Model integration | FastAPI image inference endpoint and Docker packaging | Code implemented; runtime test required |
| Edge inference | ONNX export and ONNX Runtime CPU/GPU-provider path | Code implemented; actual model export and board tests pending |
| Experiment reproducibility | Run configuration, Git revision, environment and manifest hashes, JSONL training events and resumable checkpoints | Code implemented for new runs |
| Runtime observability | Request/error counters, latency, predicted weed-area and confidence telemetry, Prometheus exposition | Code implemented; service test required |
| Environmental robustness | Deterministic brightness, contrast, shadow, noise, blur and occlusion stress-test runner | Synthetic evaluation code added; experiment results pending |
| Robotics context | Crop buffer, spray simulation and image-to-ground homography utility | Software utilities; no robot integration |
| Autonomous systems / sensor fusion | Separate M.Tech radar work: three-radar spatial fusion and multi-target tracking | Separate project evidence; not part of AgriGuard |

## Example contribution areas

### 1. Perception and dataset engineering
Apply semantic segmentation experience to weed/crop perception, build auditable image-mask data pipelines, inspect class imbalance and annotation quality, and define per-class metrics that reflect weed detection rather than relying on pixel accuracy alone.

### 2. Precision spraying decisions
Translate per-pixel weed probabilities into conservative candidate spray regions. AgriGuard's simulator uses a confidence threshold and a crop-protection buffer to create spray/no-spray masks. This is a perception-to-action prototype; it is not connected to Kilter's nozzle hardware and does not reproduce AX-1's Single Drop Technology.

### 3. Model deployment and field feedback
Contribute an inference API, ONNX export/runtime path, reproducible benchmark procedure and runtime telemetry. On a real robot, these would need to be validated against the target compute, camera, communication and actuation stack.

### 4. Robustness and evaluation
Use controlled stress tests to measure sensitivity to brightness, contrast, shadow, blur, noise and occlusion. Extend these synthetic tests with labelled field data across crops, growth stages, soil backgrounds, weather and camera conditions. Report performance degradation and failure cases, then prioritize improvements.

### 5. Robotics collaboration
Bring separate radar-perception experience in multi-sensor spatial fusion and multi-target tracking to discussions with robotics and embedded teams. That radar experience is distinct from AgriGuard's RGB vision pipeline.

## Honest current gaps

The current repository does not establish:
- Field validation on a real agricultural robot.
- A physical NVIDIA Jetson Orin Nano Super benchmark.
- A live camera-to-nozzle control loop or actuator integration.
- ROS/ROS 2 or C++ integration.
- Real weather/field robustness results; the new stress-test suite applies synthetic image corruptions.
- Production service operations, alerts, drift detection or retraining automation.
- Completed cross-dataset domain adaptation results.

These are useful next steps, not claims to make in an application until they have been implemented and measured.

## Suggested application paragraph

"My AgriGuard project is directly relevant to Kilter's crop–weed perception problem. I built and evaluated a U-Net/ResNet34 semantic-segmentation pipeline on PhenoBench, reaching 87.48% validation mIoU and 81.36% weed F1. I then extended the project towards the perception-to-action boundary with a confidence-aware spraying simulator, crop safety buffers and visual spray/no-spray outputs. I am also building reproducible model-serving, ONNX inference, benchmarking and monitoring workflows, and have added controlled image-corruption experiments to quantify robustness rather than assume it. Separately, my radar research involved fusing point clouds from three mmWave sensors and tracking multiple targets, which gives me experience collaborating across perception and autonomous-systems problems. I would be interested in applying this combination of computer vision, evaluation and robotics-oriented engineering to Kilter's real field data and robotic software stack."
