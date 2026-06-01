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
- **Warp divergence**: branch divergence tracking via AST-instrumented if/else with per-warp path analysis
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
python3 demos/Demo.py              # 9 feature tests (including multi-GPU)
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

## API Overview

| Class / Function | Purpose |
|-----------------|---------|
| `CUDASimulator` | Unified single/multi-GPU simulator |
| `DeviceReport` | Single-device diagnostic report |
| `MultiGPUReport` | Aggregated multi-GPU report |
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
