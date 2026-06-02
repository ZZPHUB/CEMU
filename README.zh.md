# CEMU — CUDA Emulator

CEMU 是一个纯 Python 实现的 CUDA GPU 行为模拟器，用于**并行算法验证与诊断**。

无需真实 GPU，无需第三方库，仅依赖 Python 标准库。

## 功能

- **Grid / Block / Thread** 层级组织与索引映射
- **Warp 调度**：全局线程池调度，确定性 / 随机交织两种模式
- **`__syncthreads()` 屏障**：Block 内所有线程同步
- **Data Race 检测**：同 Epoch 跨 Warp + 跨 Block 的 R/W、W/W 冲突
- **Race Fuzzing**：多轮随机调度交织，逐地址比较输出值集合，自动确认数据竞争
- **Shared Memory Bank 冲突**：32-Bank 模型，实时检测
- **Global Memory Coalescing**：分析 Warp 级访问地址的连续性与对齐
- **Warp Divergence**：通过 AST 插桩 if/else/while/for 实现的分支发散追踪，Counter 计数分析可检测不同迭代次数导致的发散
- **Occupancy 计算**：基于资源用量的理论占用率
- **多 GPU 模拟**：编排多个 GPU 设备，支持设备感知的内存分配、跨设备数据拷贝、每设备独立诊断报告

## 安装

无需安装，克隆即可：

```bash
git clone https://github.com/yourname/CEMU.git
cd CEMU
```

## 使用

### 运行 Demo

```bash
python3 demos/Demo.py       # 10 项功能测试（含多 GPU + 可视化）
python3 demos/DivergenceDemo.py  # 分支发散测试
```

### 编写自己的 Kernel

```python
from Cemu import CUDASimulator

Sim = CUDASimulator()

# 分配全局内存
Data = Sim.Malloc(1024, 'float32')
Result = Sim.Malloc(1024, 'float32')

# 定义 Kernel
def MyKernel(Ctx, Data, Result):
    GId = Ctx.GlobalThreadIndex
    S = Ctx.SharedArray(256, 'float32')
    S[Ctx.ThreadIdxX] = Data[GId]
    Ctx.SyncThreads()
    Result[GId] = S[Ctx.ThreadIdxX] * 2.0

# Launch + Run
Sim.Launch(MyKernel, Grid=(4,), Block=(256,), Args=(Data, Result))
Report = Sim.Run(Deterministic=False, FuzzRounds=20)

# 诊断报告
print(Report.HasRace)
print(Report.RaceDetails)
print(Report.CoalescingRatio)
```

### 串行 Kernel + 可视化

```python
from Cemu import CUDASimulator, MemoryViz

Sim = CUDASimulator()
Data = Sim.Malloc(8, 'float32')
Data.Fill([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

# 串行执行多个 kernel
Sim.Launch(lambda C, D: D.__setitem__(C.GlobalThreadIndex,
    D[C.GlobalThreadIndex] + 1.0), Args=(Data,))
Sim.Run()
S1 = [Data.GetItem(i) for i in range(8)]

Sim.Launch(lambda C, D: D.__setitem__(C.GlobalThreadIndex,
    D[C.GlobalThreadIndex] * 2.0), Args=(Data,))
Sim.Run()
S2 = [Data.GetItem(i) for i in range(8)]

# HTML 可视化，点击列头切换 ColorMap
MemoryViz.View([
    {"label": "初始",     "arrays": {"Data": [1,2,3,4,5,6,7,8]}},
    {"label": "+1 后",    "arrays": {"Data": S1}},
    {"label": "x2 后",    "arrays": {"Data": S2}},
], OutputPath="result.html")
```

### 多 GPU 示例

```python
from Cemu import CUDASimulator

Sim = CUDASimulator(DeviceCount=2)

# Device 0: 分配并填充数据
Sim.SetActiveDevice(0)
A0 = Sim.Malloc(256, 'float32')
A0.Fill([float(i) for i in range(256)])

# Device 1: 分配并从 device 0 拷贝数据
Sim.SetActiveDevice(1)
A1 = Sim.Malloc(256, 'float32')
Sim.Memcpy(A1, A0, 256)   # 跨设备拷贝

def Kernel(Ctx, Data):
    GId = Ctx.GlobalThreadIndex
    Data[GId] *= 2.0

# 在两个设备上发射
Sim.Launch(Kernel, Grid=(2,), Block=(128,), Args=(A0,), DeviceId=0)
Sim.Launch(Kernel, Grid=(2,), Block=(128,), Args=(A1,), DeviceId=1)

Report = Sim.Run(Deterministic=True)
print(Report.GetDeviceReport(0).CoalescingRatio)
print(Report.GetDeviceReport(1).BankConflicts)
```

## API 总览

| 类 / 函数 | 用途 |
|-----------|------|
| `CUDASimulator` | 统一单/多 GPU 模拟器 |
| `DeviceReport` | 单设备诊断报告 |
| `MultiGPUReport` | 聚合多 GPU 报告 |
| `MemoryViz` | 交互式 HTML 内存可视化 |
| `DeviceBuffer` | 全局内存 |
| `SharedArray` | 共享内存（Block 内共享） |
| `KernelContext` | 线程上下文 |
| `WarpScheduler` | 全局线程调度 |
| `RaceDetector` | 数据竞争检测 |
| `BankAnalyzer` | Bank 冲突分析 |
| `CoalescingAnalyzer` | 合并访问分析 |
| `DivergenceAnalyzer` | 分支发散追踪 |
| `OccupancyCalculator` | 占用率计算 |

详见 `API_DOCUMENT.zh.md`。

## 架构

```
Cemu/
├── __init__.py
├── Simulator.py           # CUDASimulator（统一，DeviceCount=N）
├── Memory.py              # DeviceBuffer, SharedArray
├── Context.py             # KernelContext
├── Instrumenter.py        # AST 变换 (kernel → generator)
├── Scheduler.py           # WarpScheduler
├── Visualizer.py          # MemoryViz（交互式 HTML 内存视图）
├── Report.py              # DeviceReport, MultiGPUReport
└── Analysis/
    ├── RaceDetector.py
    ├── BankAnalyzer.py
    ├── CoalescingAnalyzer.py
    ├── DivergenceAnalyzer.py
    └── OccupancyCalculator.py
```

## 执行模型

1. **AST 变换**：`Instrumenter` 将用户 Kernel 中的 `Buf[Idx]` / `SyncThreads()` 替换为 `yield from` 生成器调用
2. **线程级生成器**：每个线程一个生成器实例，每个 `yield from` = 一次内存访问或同步
3. **全局调度**：`WarpScheduler` 维护全部线程的 ReadyQueue，确定性（Round-Robin）或随机（Fuzzing）步进
4. **Barrier**：`__syncthreads()` 到达后线程进入 WaitingMap，全部到齐后释放
5. **分析**：Trace 收集后由各 Analyzer 产出诊断报告

## 许可证

MIT
