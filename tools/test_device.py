import torch
import torch.nn as nn

print(torch.__version__)
print(torch.cuda.is_available())    # 检查是否有可用的GPU
print(torch.cuda.current_device())  # 获取当前GPU的编号
print(torch.cuda.get_device_name(0))  # 打印当前GPU的型号

# 检查当前GPU是否支持CUDA
if torch.cuda.is_available():
    print("CUDA is supported")  # 如果支持CUDA，则打印"CUDA is supported"
    print(f"CUDA Version: {torch.version.cuda}")  # 打印CUDA的版本


