import torch
import time

# --- 配置参数 ---
DEVICE = "cuda"
MATRIX_SIZE = 10000  # 矩阵大小 (10000x10000)，可以根据显存调整
N_WARMUP = 5         # 预热运行次数
N_ITERATIONS = 20    # 实际测试迭代次数

def benchmark_matmul(matrix_size, dtype, use_amp=False):
    """
    测试矩阵乘法的函数
    :param matrix_size: 矩阵维度
    :param dtype: 数据类型 (torch.float32 或 torch.float16)
    :param use_amp: 是否使用 torch.cuda.amp.autocast
    """
    
    print(f"\n--- 开始测试: Dtype={dtype}, AMP={use_amp} ---")
    
    # 1. 在CPU上创建数据，然后移动到GPU
    # 使用 .to(dtype) 来指定精度
    try:
        a = torch.randn(matrix_size, matrix_size, device=DEVICE, dtype=dtype)
        b = torch.randn(matrix_size, matrix_size, device=DEVICE, dtype=dtype)
    except RuntimeError as e:
        print(f"创建 {matrix_size}x{matrix_size} 矩阵失败 (Dtype: {dtype}): {e}")
        print("您可能需要减小 MATRIX_SIZE")
        return None, None

    # 2. 预热 (Warmup)
    # 第一次CUDA操作会包含一些初始化开销，我们将其排除
    print(f"正在预热 ({N_WARMUP} 次迭代)...")
    for _ in range(N_WARMUP):
        if use_amp:
            with torch.cuda.amp.autocast():
                _ = torch.matmul(a, b)
        else:
            _ = torch.matmul(a, b)
    
    # 确保预热完成
    torch.cuda.synchronize()

    # 3. 实际基准测试
    # 我们使用 torch.cuda.Event 来精确测量GPU执行时间
    print(f"正在运行基准测试 ({N_ITERATIONS} 次迭代)...")
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    
    start_event.record() # 记录开始时间
    
    for _ in range(N_ITERATIONS):
        if use_amp:
            # 自动混合精度：PyTorch会自动将矩阵乘法切换到 FP16
            with torch.cuda.amp.autocast():
                _ = torch.matmul(a, b)
        else:
            # 严格使用指定精度 (FP32 或 FP16)
            _ = torch.matmul(a, b)

    end_event.record() # 记录结束时间
    
    # 4. 计算结果
    torch.cuda.synchronize() # 等待所有GPU操作完成
    
    total_time_ms = start_event.elapsed_time(end_event)
    avg_time_s = (total_time_ms / N_ITERATIONS) / 1000.0
    
    # 计算 TFLOPS (万亿次浮点运算每秒)
    # 矩阵乘法 (N,N) * (N,N) 的计算量约为 2 * N^3
    flops = 2 * (matrix_size ** 3)
    tflops = (flops / avg_time_s) / (10**12)
    
    print(f"测试完成。平均时间: {avg_time_s:.6f} 秒")
    return avg_time_s, tflops


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("错误: 未检测到 CUDA! 请检查您的 PyTorch 和驱动安装。")
        exit()

    print(f"检测到 GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 版本: {torch.version.cuda}")
    print(f"矩阵大小: {MATRIX_SIZE}x{MATRIX_SIZE}\n")

    # --- 测试 1: FP32 (单精度) 性能 ---
    # 这主要测试的是常规 CUDA 核心
    avg_time_fp32, tflops_fp32 = benchmark_matmul(
        MATRIX_SIZE, 
        dtype=torch.float32, 
        use_amp=False
    )
    if tflops_fp32:
        print(f"==> FP32 性能: {tflops_fp32:.2f} TFLOPS")

    # --- 测试 2: AMP (自动混合精度) 性能 ---
    # 这将激活 Tensor Cores (张量核心)
    # PyTorch 的 autocast 会自动将 matmul 转换为 FP16/TF32 来加速
    avg_time_amp, tflops_amp = benchmark_matmul(
        MATRIX_SIZE, 
        dtype=torch.float32, # 输入仍为FP32，AMP会自动转换
        use_amp=True
    )
    if tflops_amp:
        print(f"==> AMP (Tensor Core) 性能: {tflops_amp:.2f} TFLOPS")

    # --- 总结 ---
    if tflops_fp32 and tflops_amp:
        speedup = tflops_amp / tflops_fp32
        print(f"\n--- 总结 (RTX 5060 Ti) ---")
        print(f"FP32 算力: {tflops_fp32:.2f} TFLOPS")
        print(f"AMP 算力: {tflops_amp:.2f} TFLOPS")
        print(f"==> Tensor Core 加速比: {speedup:.2f}x")