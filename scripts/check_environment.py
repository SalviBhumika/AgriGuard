import torch,sys,platform
print("Python:",sys.version)
print("Platform:",platform.platform())
print("PyTorch:",torch.__version__)
print("CUDA available:",torch.cuda.is_available())
if torch.cuda.is_available():
 print("GPU:",torch.cuda.get_device_name(0))
 print("CUDA:",torch.version.cuda)
else: print("No CUDA GPU detected. Full 512px ResNet training is not recommended.")
