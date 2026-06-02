# CEMU — CUDA Emulator

CEMU is a pure-Python CUDA GPU behavior simulator for **parallel algorithm verification and diagnostics**.

No real GPU required. No third-party dependencies. Only the Python standard library.

## Features

- **Grid / Block / Thread** hierarchy and index mapping
- **Warp scheduling**: global thread pool with deterministic round-robin and random interleaving (fuzzing)
- **`__syncthreads()` barrier**: block-wide thread synchronization
- **Data race detection**: cross-warp within same epoch + cross-block R/W and W/W conflicts
- **Race fuzzing**: multiple random-schedule rounds with per-address output comparison — automatically confirms data races
- **Shared memory bank conflicts**: 32-bank model with real-time detection
- **Global memory coalescing**: warp-level address contiguity and alignment analysis
- **Warp divergence**: branch divergence tracking via AST-instrumented if/else/while/for with Counter-based per-warp analysis (detects different iteration counts)
- **Occupancy calculation**: theoretical occupancy based on resource usage
- **Multi-GPU simulation**: orchestrate multiple GPU devices with device-aware memory allocation, cross-device memcpy, and per-device diagnostic reports

## Installation

No installation required. Clone and run:

```bash
git clone https://github.com/yourname/CEMU.git
cd CEMU
```

## Usage

### Run Demos

```bash
python3 demos/Demo.py              # 10 feature tests (including multi-GPU + visualization)
python3 demos/DivergenceDemo.py    # warp divergence tests
```

### Write Your Own Kernel

```python
from Cemu import CUDASimulator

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

### Multi-GPU Example

```python
from Cemu import CUDASimulator

Sim = CUDASimulator(DeviceCount=2)

# Device 0: allocate and fill
Sim.SetActiveDevice(0)
A0 = Sim.Malloc(256, 'float32')
A0.Fill([float(i) for i in range(256)])

# Device 1: allocate and copy from device 0
Sim.SetActiveDevice(1)
A1 = Sim.Malloc(256, 'float32')
Sim.Memcpy(A1, A0, 256)   # cross-device copy

def Kernel(Ctx, Data):
    GId = Ctx.GlobalThreadIndex
    Data[GId] *= 2.0

# Launch on both devices
Sim.Launch(Kernel, Grid=(2,), Block=(128,), Args=(A0,), DeviceId=0)
Sim.Launch(Kernel, Grid=(2,), Block=(128,), Args=(A1,), DeviceId=1)

Report = Sim.Run(Deterministic=True)
print(Report.GetDeviceReport(0).CoalescingRatio)
print(Report.GetDeviceReport(1).BankConflicts)
```

### Serial Kernels + Visualization Example

```python
from Cemu import CUDASimulator, MemoryViz

Sim = CUDASimulator()
Data = Sim.Malloc(8, 'float32')
Data.Fill([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])

# Run multiple kernels serially on the same data
Sim.Launch(lambda Ctx, D: D.__setitem__(Ctx.GlobalThreadIndex,
    D[Ctx.GlobalThreadIndex] + 1.0), Args=(Data,))
Sim.Run()
AfterK1 = [Data.GetItem(i) for i in range(8)]

Sim.Launch(lambda Ctx, D: D.__setitem__(Ctx.GlobalThreadIndex,
    D[Ctx.GlobalThreadIndex] * 2.0), Args=(Data,))
Sim.Run()
AfterK2 = [Data.GetItem(i) for i in range(8)]

# Interactive HTML report with ColorMap
MemoryViz.View([
    {"label": "Initial",  "arrays": {"Data": [1,2,3,4,5,6,7,8]}},
    {"label": "After +1", "arrays": {"Data": AfterK1}},
    {"label": "After x2", "arrays": {"Data": AfterK2}},
], OutputPath="result.html")
# Click any column header in the HTML to set the Colormap
```

## API Overview

| Class / Function | Purpose |
|-----------------|---------|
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

## Architecture

```
Cemu/
├── __init__.py
├── Simulator.py           # CUDASimulator (unified, DeviceCount=N)
├── Memory.py              # DeviceBuffer, SharedArray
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

## Execution Model

1. **AST transformation**: `Instrumenter` rewrites `Buf[Idx]` and `SyncThreads()` into `yield from` generator calls
2. **Per-thread generators**: each thread has its own generator instance; each `yield from` = one memory access or sync
3. **Global scheduling**: `WarpScheduler` maintains a shared ReadyQueue for all threads, stepping them in round-robin (deterministic) or random (fuzzing) order
4. **Barrier**: on `__syncthreads()`, threads enter a per-block WaitingMap; all threads must arrive before any proceeds
5. **Analysis**: after execution, the trace is analyzed by each component to produce the diagnostic report

## License

MIT
