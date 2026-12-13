# Jetson Orin Nano Super test procedure

## Status

The repository contains a repeatable benchmark procedure. **No physical Jetson Orin Nano Super measurements have been collected or claimed yet.** Run this procedure on the actual target board and archive the raw `tegrastats.log` and JSON report.

## 1. Prepare the device

1. Use the NVIDIA Jetson Orin Nano Super Developer Kit with a supported JetPack image and stable power supply.
2. Record the board SKU, JetPack/L4T version, power mode, storage, ambient temperature and cooling configuration.
3. Install the ONNX Runtime build compatible with that JetPack release. Do not assume the generic x86 Colab ONNX Runtime wheel is appropriate for Jetson ARM64.
4. Confirm the provider you intend to benchmark is available:

```bash
python -c "import onnxruntime as ort; print(ort.__version__); print(ort.get_available_providers())"
tegrastats --help
```

Use `CUDAExecutionProvider` only if the installed Jetson ONNX Runtime build actually exposes it; otherwise use `CPUExecutionProvider` and report that clearly.

## 2. Transfer model and a fixed image

Copy the exported ONNX model, its `.onnx.json` sidecar and a fixed test image to the Jetson. The sidecar contains the expected 512-pixel input and preprocessing contract.

## 3. Validate the export before measuring

Run the parity check on the Jetson or first on a development host with the same ONNX file:

```bash
python -m src.deployment.validate_onnx_parity \
  --checkpoint best.pt --model agriguard_unet_resnet34_512.onnx \
  --image field_sample.png --provider CPUExecutionProvider \
  --out-json results/onnx_parity.json
```

Do not interpret speed results as a valid replacement for the PyTorch model unless the probability and prediction-agreement tolerances pass.

## 4. Run the benchmark

From the AgriGuard repository root:

```bash
pip install -r requirements-edge.txt
ORT_PROVIDER=CPUExecutionProvider ORT_THREADS=4 \
  bash scripts/jetson/run_jetson_benchmark.sh \
  agriguard_unet_resnet34_512.onnx field_sample.png results/jetson
```

If CUDAExecutionProvider is present in the Jetson ONNX Runtime build, repeat with `ORT_PROVIDER=CUDAExecutionProvider` and record that as a separate configuration.

The script collects:
- **Model-only latency/FPS:** ONNX Runtime execution plus softmax/argmax for a preprocessed tensor.
- **Image-to-mask latency/FPS:** image file decode, resize, normalization, inference and in-memory PNG mask encoding.
- **Memory:** mean/max RAM usage samples from `tegrastats`.
- **Power:** mean/max input-rail telemetry when the board exposes `VDD_IN` or `POM_5V_IN`.
- **GPU utilisation:** GR3D_FREQ samples, where available.
- **Raw evidence:** unmodified `tegrastats.log` and benchmark JSON files.

## 5. Reporting

Archive `results/jetson/jetson_benchmark_summary.json`, `tegrastats.log`, model SHA-256, ONNX Runtime version/provider, JetPack version, power mode and cooling conditions.

Use a wall power meter for whole-system power claims. tegrastats input-rail telemetry is useful device telemetry but is not the same as wall power. Repeat measurements after warm-up and under a stable power mode; report median and p95 latency as well as mean.

The image-to-mask pipeline is not full robot end-to-end latency: camera capture, transport, robot localisation, coordinate calibration, command scheduling and nozzle actuation are excluded. Do not compare it directly with a full AX-1 spraying cycle.
