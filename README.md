# CEMU — CUDA Emulator

> **[中文版本](./README.zh.md)**

CEMU is a pure-Python CUDA GPU behavior simulator for **parallel algorithm verification and diagnostics**.
No real GPU required. No third-party dependencies. Only the Python standard library.

---

## Features

- **Grid / Block / Thread** hierarchy and index mapping
- **Warp scheduling**: deterministic round-robin and random interleaving (fuzzing)
- **`__syncthreads()` barrier**: block-wide thread synchronization
- **Data race detection**: cross-warp within same epoch + cross-block R/W and W/W conflicts
- **Race fuzzing**: multiple random-schedule rounds with per-address output comparison — automatically confirms data races
- **Shared memory bank conflicts**: 32-bank model with real-time detection
- **Global memory coalescing**: warp-level address contiguity and alignment analysis
- **Warp divergence**: AST-instrumented if/else/while/for with Counter-based per-warp analysis (detects different iteration counts)
- **Occupancy calculation**: theoretical occupancy based on resource usage
- **Multi-GPU simulation**: orchestrate multiple GPU devices with device-aware memory allocation, cross-device memcpy, and per-device diagnostic reports
- **Interactive HTML visualization**: multi-step array comparison, click any column header to set dynamic ColorMap

---

## Quick Start

### Installation

```bash
pip install cemu-cuda
```

### Run Demos

```bash
python3 demos/UtilityDemo.py
python3 demos/DivergenceDemo.py
```

### Write Your Own Kernel

```python
from Cemu import CUDASimulator, MemoryViz

Sim = CUDASimulator()
Data = Sim.Malloc(1024, 'float32')
Result = Sim.Malloc(1024, 'float32')

def MyKernel(Ctx, Data, Result):
    GId = Ctx.GlobalThreadIndex
    S = Ctx.SharedArray(256, 'float32')
    S[Ctx.ThreadIdxX] = Data[GId]
    Ctx.SyncThreads()
    Result[GId] = S[Ctx.ThreadIdxX] * 2.0

Sim.Launch(MyKernel, Grid=(4,), Block=(256,), Args=(Data, Result))
Report = Sim.Run(Deterministic=False, FuzzRounds=20)

print(Report.HasRace)
print(Report.RaceDetails)
print(Report.CoalescingRatio)
```

### Multi-GPU

```python
Sim = CUDASimulator(DeviceCount=2)

Sim.SetActiveDevice(0)
A0 = Sim.Malloc(256, 'float32')
A0.Fill([float(i) for i in range(256)])

Sim.SetActiveDevice(1)
A1 = Sim.Malloc(256, 'float32')
Sim.Memcpy(A1, A0, 256)

def Kernel(Ctx, Data):
    Data[Ctx.GlobalThreadIndex] *= 2.0

Sim.Launch(Kernel, Grid=(2,), Block=(128,), Args=(A0,), DeviceId=0)
Sim.Launch(Kernel, Grid=(2,), Block=(128,), Args=(A1,), DeviceId=1)

Report = Sim.Run()
print(Report.GetDeviceReport(0).CoalescingRatio)
```

### Visualization

```python
Before = [Data.GetItem(i) for i in range(Data.GetLength())]
# ... run kernel ...
After  = [Data.GetItem(i) for i in range(Data.GetLength())]

MemoryViz.View([
    {"label": "Before", "arrays": {"Data": Before}},
    {"label": "After",  "arrays": {"Data": After}},
], OutputPath="result.html")
```

---

## API Overview

| Class | Purpose |
|-------|---------|
| `CUDASimulator` | Unified single/multi-GPU simulator |
| `DeviceReport` | Single-device diagnostic report |
| `MultiGPUReport` | Aggregated multi-GPU report |
| `MemoryViz` | Interactive HTML memory visualization |
| `DeviceBuffer` | Global memory buffer |
| `SharedArray` | Per-block shared memory |
| `KernelContext` | Per-thread execution context |
| `WarpScheduler` | Global thread scheduler |
| `RaceDetector` | Data race detection |
| `BankAnalyzer` | Shared memory bank conflict analysis |
| `CoalescingAnalyzer` | Global memory coalescing analysis |
| `DivergenceAnalyzer` | Warp divergence tracking |
| `OccupancyCalculator` | Theoretical occupancy calculation |

See `API_DOCUMENT.en.md` for full details.

---

## Architecture

```
Cemu/
├── Simulator.py           # CUDASimulator (unified, DeviceCount=N)
├── Memory.py              # DeviceBuffer, SharedArray, BranchRecord
├── Context.py             # KernelContext
├── Instrumenter.py        # AST transformation (kernel → generator)
├── Scheduler.py           # WarpScheduler
├── Visualizer.py          # MemoryViz (interactive HTML memory view)
├── Report.py              # DeviceReport, MultiGPUReport
└── Analysis/
    ├── RaceDetector.py
    ├── BankAnalyzer.py
    ├── CoalescingAnalyzer.py
    ├── DivergenceAnalyzer.py
    └── OccupancyCalculator.py
```

---

## Execution Model

1. **AST transformation**: `Instrumenter` rewrites `Buf[Idx]`, `SyncThreads()`, `if/while/for` into `yield from` generator calls
2. **Per-thread generators**: each thread has its own generator instance; each `yield from` = one memory access, sync, or branch record
3. **Global scheduling**: `WarpScheduler` maintains a shared ReadyQueue, stepping threads in round-robin or random (fuzzing) order
4. **Barrier**: on `__syncthreads()`, threads enter a per-block WaitingMap; all threads must arrive before any proceeds
5. **Analysis**: the execution trace is analyzed by each component to produce the diagnostic report
6. **Visualization**: `MemoryViz.View()` generates interactive HTML reports with clickable column headers for ColorMap switching

---

## Author

**Zhang ZhiPeng**  
Email: zzp3571669089@gmail.com

## License

MIT
