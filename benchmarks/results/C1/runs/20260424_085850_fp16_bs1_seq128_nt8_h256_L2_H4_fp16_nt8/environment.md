# Environment Report
- Time: 2026-04-24 08:58:50.801166

- Platform: Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.35

- Python: 3.10.12

- PyTorch: 2.10.0+cu128

- torch.version.cuda: 12.8

- CUDA available: True

- GPU count: 1

- GPU name: NVIDIA GeForce RTX 3060

- GPU total memory: 12.00 GB
- Compute capability: 8.6

- cuDNN available: True

- cuDNN version: 91002

- CUDA current device: 0


## nvcc --version
```textnvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2024 NVIDIA Corporation
Built on Thu_Mar_28_02:18:24_PDT_2024
Cuda compilation tools, release 12.4, V12.4.131
Build cuda_12.4.r12.4/compiler.34097967_0
```


## nvidia-smi
```textFri Apr 24 08:58:50 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 590.52.01              Driver Version: 591.74         CUDA Version: 13.1     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3060        On  |   00000000:01:00.0  On |                  N/A |
| 30%   36C    P8             10W /  170W |     866MiB /  12288MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A              27      G   /Xwayland                             N/A      |
+-----------------------------------------------------------------------------------------+
```
