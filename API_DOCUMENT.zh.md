# CEMU — CUDA 模拟器 API 文档

> **版本:** 1.3
> **用途:** 在模拟 CUDA GPU 上进行并行算法验证
> **核心能力:** Warp 分支发散（if/else/while/for、Counter 计数分析）、共享内存 Bank 冲突、全局内存合并访问、数据竞争检测（含跨 Block）、占用率计算、随机交织 Race Fuzzing、多 GPU 设备编排、交互式 HTML 内存可视化

---

## 1. 包结构

```
Cemu/
├── __init__.py
├── Simulator.py             # CUDASimulator（统一，DeviceCount=N）
├── Memory.py                # DeviceBuffer, SharedArray, BranchRecord
├── Context.py               # KernelContext
├── Instrumenter.py          # AST 变换
├── Scheduler.py             # WarpScheduler
├── Visualizer.py            # MemoryViz（交互式 HTML 内存视图）
├── Report.py                # DeviceReport, MultiGPUReport
└── Analysis/
    ├── __init__.py
    ├── RaceDetector.py
    ├── BankAnalyzer.py
    ├── CoalescingAnalyzer.py
    ├── DivergenceAnalyzer.py
    └── OccupancyCalculator.py
```

---

## 2. 核心约定

### 2.1 命名规则

所有用户可见的符号（方法、属性、参数、类、模块）使用 **PascalCase**，不含下划线或连字符。

| 风格 | 示例 |
|-------|---------|
| 类 | `CUDASimulator`, `DeviceBuffer`, `KernelContext` |
| 方法 | `Simulator.Malloc()`, `Buffer.GetItem()` |
| 属性 | `Ctx.ThreadIdxX`, `Report.HasRace` |
| 参数 | `Deterministic`, `FuzzRounds` |
| 模块 | `Cemu`, `Analysis` |

### 2.2 内部方法

以 `_Cemu` 为前缀的方法是内部方法，由 Instrumenter 生成，用户代码**不应直接调用**。

| 内部方法 | 用途 |
|----------------|---------|
| `_CemuRead(Index, Ctx)` | 记录读访问，yield 给调度器 |
| `_CemuWrite(Index, Value, Ctx)` | 记录写访问，yield 给调度器 |
| `_CemuSync()` | Block 屏障，yield SyncRecord 给调度器 |

### 2.3 Kernel 中的 Python 语法

在 kernel 函数内部，用户使用**标准 Python 下标语法**（`Buf[Idx]`、`Buf[Idx] = Val`）。Instrumenter 在加载时自动将它们变换为 `_CemuRead`/`_CemuWrite` 的 yield 调用。

在 kernel 外部（主机端设置），用户调用 **PascalCase 方法**（`Buf.GetItem(Idx)`、`Buf.SetItem(Idx, Val)`）。

---

## 3. 类参考

### 3.1 CUDASimulator（`Simulator.py`）

统一的单/多 GPU 模拟器编排器。

当 `DeviceCount=1`（默认）时，行为与经典单 GPU 模拟器一致——`Run()` 返回 `DeviceReport`。

当 `DeviceCount>1` 时，`Run()` 返回包含每个设备 `DeviceReport` 的 `MultiGPUReport`。

```python
class CUDASimulator:
    """
    适用于单设备和多设备操作统一的 CUDA GPU 模拟器。

    管理一个或多个 GPU 设备。每个设备有独立的内存、
    调度器和诊断报告。
    """
```

#### 3.1.1 构造器

```python
def __init__(self, DeviceCount=1, MaxThreadsPerBlock=1024,
             MaxWarpsPerSM=32, MaxSharedMemoryPerBlock=49152):
    """
    @param DeviceCount:            GPU 设备数量（默认 1）
    @param MaxThreadsPerBlock:     每 Block 最大线程数（每设备）
    @param MaxWarpsPerSM:          每 SM 最大 Warp 数（每设备）
    @param MaxSharedMemoryPerBlock: 每 Block 最大共享内存字节数（每设备）

    当 DeviceCount < 1 时引发 ValueError。
    """
```

#### 3.1.2 设备管理

```python
@property
def DeviceCount(self):
    """int: 此模拟器管理的 GPU 设备数量。"""

def SetActiveDevice(self, DeviceId):
    """
    切换后续 Malloc/Launch 调用的活动设备。
    @param DeviceId: GPU 设备索引（0 .. DeviceCount-1）
    当 DeviceId 超出范围时引发 ValueError。
    """

def GetActiveDevice(self):
    """
    返回当前活动设备 ID。
    @return: int 设备索引
    """

def GetDevice(self, DeviceId):
    """
    访问底层每设备引擎（高级用途）。
    @param DeviceId: GPU 设备索引
    @return: _DeviceEngine（内部）
    """

def GetDeviceReport(self, DeviceId):
    """
    返回指定设备的 DeviceReport。
    当 DeviceCount=1 时，GetDeviceReport(0) 等价于 GetReport()。
    @param DeviceId: GPU 设备索引
    @return: DeviceReport
    """
```

#### 3.1.3 内存管理

```python
def Malloc(self, Size, DType='float32'):
    """
    在活动设备上分配设备端全局内存缓冲区。

    @param Size:   元素数量
    @param DType:  数据类型字符串（'float32', 'int32', 'float64', 'int64'）
    @return:       绑定到活动设备的 DeviceBuffer 实例

    当 DType 不支持时引发 ValueError。
    """

def Memcpy(self, Dst, Src, Count=None):
    """
    在两个 DeviceBuffer 之间拷贝数据（跨设备或同设备）。

    @param Dst:    目标 DeviceBuffer
    @param Src:    源 DeviceBuffer
    @param Count:  要拷贝的元素数量（None = 取两者大小的较小值）

    当 Dst 或 Src 不是 DeviceBuffer 时引发 TypeError。
    当 Count 超过任一缓冲区大小时引发 ValueError。
    """
```

#### 3.1.4 Launch

```python
def Launch(self, KernelFn, Grid=(1,), Block=(256,), Args=None, DeviceId=None):
    """
    在指定设备上注册 kernel。不会立即执行。

    @param KernelFn:  Python 函数（用户 kernel）。将由 Instrumenter 进行 AST 变换。
    @param Grid:      元组 (GridDimX,) — Block 数量（仅 1D）
    @param Block:     元组 (BlockDimX,) — 每 Block 线程数（仅 1D）
    @param Args:      传递给 KernelFn 的参数列表。可包含 DeviceBuffer 实例。
    @param DeviceId:  目标 GPU 设备（None = 活动设备）

    当 KernelFn 不可调用时引发 TypeError。
    当 Grid/Block 维度超出限制或 DeviceId 超出范围时引发 ValueError。
    """
```

#### 3.1.5 Run

```python
def Run(self, Deterministic=True, FuzzRounds=20):
    """
    在所有设备上顺序执行 kernel。
    每个注册了 kernel 的设备会在下一个设备开始前运行完毕。

    @param Deterministic:  True = 固定 Warp 顺序（轮询）
                           False = 每轮随机交织
    @param FuzzRounds:     当 Deterministic=False 时的 Fuzzing 轮数。
                           必须 >= 1。当 Deterministic=True 时忽略。
    @return:               DeviceReport（DeviceCount=1）
                            或 MultiGPUReport（DeviceCount>1）

    Fuzzing 模式：
      - 每轮使用不同的随机种子进行 Warp 调度
      - 所有轮次结束后，逐元素比较输出缓冲区
      - 跨轮值不同的地址 → 已确认的竞争

    当没有任何设备注册 kernel 时引发 RuntimeError。
    """
```

#### 3.1.6 GetReport

```python
def GetReport(self):
    """
    返回最近一次 Run() 调用的报告。

    @return: DeviceReport（DeviceCount=1）
              或 MultiGPUReport（DeviceCount>1）

    当 Run() 尚未被调用时引发 RuntimeError。
    """
```

---

### 3.2 DeviceBuffer（`Memory.py`）

表示 GPU 全局内存分配。

```python
class DeviceBuffer:
    """
    模拟的设备端全局内存缓冲区。

    记录所有读/写访问以供后续 Trace 分析。
    """
```

#### 3.2.1 GetItem / SetItem

```python
def GetItem(self, Index):
    """
    读取 Index 处的值。仅限主机端访问（直接访问，不会 yield 给调度器）。

    @param Index:  整数索引（从 0 开始）
    @return:       Index 处的值

    当 Index 越界时引发 IndexError。
    """

def SetItem(self, Index, Value):
    """
    在 Index 处写入 Value。仅限主机端访问。

    @param Index:  整数索引（从 0 开始）
    @param Value:  要写入的值（类型必须与 DType 匹配）

    当 Index 越界时引发 IndexError。
    """
```

#### 3.2.2 GetLength / GetDType

```python
def GetLength(self):
    """返回缓冲区中的元素数量。"""

def GetDType(self):
    """返回 dtype 字符串（'float32', 'int32' 等）。"""
```

#### 3.2.3 Fill

```python
def Fill(self, Values):
    """
    从列表或数组批量填充缓冲区。

    @param Values:  可迭代的值。必须与缓冲区长度匹配。

    当长度不匹配时引发 ValueError。
    """
```

#### 3.2.4 Python 语法支持

```python
def __getitem__(self, Key):
    """委托给 GetItem() — 允许在主机代码中使用 buf[0] 语法。"""

def __setitem__(self, Key, Value):
    """委托给 SetItem() — 允许在主机代码中使用 buf[0] = x 语法。"""
```

#### 3.2.5 内部方法（Instrumenter 目标）

```python
def _CemuRead(self, Index, Ctx):
    """
    [内部] 基于生成器的读钩子。
    记录访问到 Trace，yield 给调度器，恢复后返回值。

    @yield:  AccessRecord（由 WarpScheduler 接收）
    @return: Index 处的值（调度器恢复生成器后）
    """

def _CemuWrite(self, Index, Value, Ctx):
    """
    [内部] 基于生成器的写钩子。
    记录访问到 Trace，yield 给调度器，恢复。

    @yield:  AccessRecord（由 WarpScheduler 接收）
    """
```

---

### 3.3 SharedArray（`Memory.py`）

表示每 Block 的共享内存。接口与 DeviceBuffer 相同但：

- 每个 Block 有**自己的实例**（隔离，无跨 Block 访问）
- 访问模式会实时分析 **32-Bank 冲突**
- 索引跟踪 bank_id = `(byte_offset / element_size) % 32`

```python
class SharedArray:
    """
    带 Bank 冲突检测的每 Block 共享内存。
    """

    def __init__(self, Size, DType, BlockId, BankAnalyzer):
        """
        @param Size:     元素数量
        @param DType:    元素 dtype（'float32', 'int32' 等）
        @param BlockId:  所属 Block ID（用于 Trace 归属）
        @param BankAnalyzer: 用于实时冲突跟踪的共享 BankAnalyzer 实例
        """
```

#### 3.3.1 方法

```python
def GetItem(self, Index):
    """读取值（主机端，不会 yield）。"""

def SetItem(self, Index, Value):
    """写入值（主机端，不会 yield）。"""

def GetLength(self):
    """返回元素数量。"""
```

#### 3.3.2 内部方法

```python
def _CemuRead(self, Index, Ctx):
    """
    [内部] 基于生成器的读操作。
    记录包含 bank_id 的 AccessRecord。BankAnalyzer 检查
    同一 Warp 中其他活动线程的冲突。
    @yield: AccessRecord
    """

def _CemuWrite(self, Index, Value, Ctx):
    """
    [内部] 基于生成器的写操作。
    与 _CemuRead 相同的 Bank 冲突跟踪。
    @yield: AccessRecord
    """
```

---

### 3.4 KernelContext（`Context.py`）

作为第一个参数传递给每个 kernel 调用。

```python
class KernelContext:
    """
    每线程执行上下文。

    提供线程索引、Block 索引、共享内存分配
    和同步原语。
    """
```

#### 3.4.1 只读属性

```python
@property
def ThreadIdxX(self):
    """Block 内的线程索引（0 .. BlockDimX-1）。"""

@property
def BlockIdxX(self):
    """Grid 内的 Block 索引（0 .. GridDimX-1）。"""

@property
def BlockDimX(self):
    """每 Block 的线程数（来自 Launch 的 Block 参数）。"""

@property
def GridDimX(self):
    """Block 数量（来自 Launch 的 Grid 参数）。"""

@property
def GlobalThreadIndex(self):
    """
    全局 1D 线程索引。
    计算公式：BlockIdxX * BlockDimX + ThreadIdxX
    """

@property
def WarpId(self):
    """Block 内的 Warp 索引。计算公式：ThreadIdxX // 32。"""

@property
def LaneId(self):
    """Warp 内的线程位置（0-31）。计算公式：ThreadIdxX % 32。"""
```

#### 3.4.2 SharedArray

```python
def SharedArray(self, Size, DType='float32'):
    """
    声明每 Block 共享内存。返回 SharedArray 实例。
    SharedArray 的作用域限定在调用它的 Block — 不同 Block
    有独立的实例。

    @param Size:   元素数量
    @param DType:  元素 dtype
    @return:       SharedArray

    当总共享内存超过 MaxSharedMemoryPerBlock 时引发 RuntimeError。
    """
```

#### 3.4.3 SyncThreads

```python
def SyncThreads(self):
    """
    Block 级同步屏障。

    Block 中所有线程必须到达此调用，任何线程才能继续。
    Instrumenter 将其变换为 _CemuSync()，后者向调度器
    产生 SyncRecord。

    行为：
      - 调度器将此 Warp 标记为已到达屏障
      - 当 Block 中所有 Warp 到达后，调度器恢复它们全部
      - 死锁检测：如果有 Warp 在未到达同步点的情况下终止
        而其他 Warp 仍在等待，调度器将引发 DeadlockError

    当不是所有线程都到达屏障时引发 DeadlockError。
    """
```

#### 3.4.4 内部方法

```python
def _CemuSync(self):
    """
    [Internal] 向调度器产生 SyncRecord。
    @yield: SyncRecord { BlockId, WarpId, LaneId }
    """

def _CemuBranchEnter(self, BranchSite, Path):
    """
    [Internal] 向调度器产生 BranchRecord，用于发散追踪。

    由 Instrumenter 在每个 if/else 分支点注入的代码调用。
    @param BranchSite: int — 该分支点的唯一 ID
    @param Path:       str — 'if' 或 'else'
    @yield: BranchRecord { BlockId, WarpId, LaneId, BranchSite, Path }
    """
```

---

### 3.5 WarpScheduler（`Scheduler.py`）

管理全局 Warp 池的执行。所有 Block 的 Warp 共享一个调度器。

```python
class WarpScheduler:
    """
    管理全局 Warp 生成器池。

    支持确定性（轮询）和随机（Fuzzing）调度。
    """
```

#### 3.5.1 接口（由 CUDASimulator 使用）

```python
def AddWarp(self, Generator, BlockId, WarpId):
    """
    将 Warp 生成器注册到就绪队列。

    @param Generator:  经过插桩的 kernel 生成器对象
    @param BlockId:    所属 Block ID
    @param WarpId:     Block 内的 Warp ID
    """

def RunAll(self):
    """
    使用轮询顺序执行所有 Warp 直至完成。

    处理流程：
      1. 从 ReadyQueue 弹出下一个 Warp
      2. 调用 next(Generator) → 接收 AccessRecord 或 SyncRecord
      3. 如果是 AccessRecord：记录到 AccessTrace，将 Warp 放回 ReadyQueue
      4. 如果是 SyncRecord：
           a. 将 Warp 添加到 BlockWaitingMap[BlockId]
           b. 如果 BlockWaitingMap[BlockId] 包含所有 Warp：
                恢复所有 → 全部移到 ReadyQueue
           c. 否则：Warp 保持等待状态
      5. 重复直到 ReadyQueue 和 WaitingMap 都为空

    @return: AccessRecord 列表（完整执行 Trace）
    """

def RunAllFuzz(self, RandomSeed=None):
    """
    与 RunAll 相同，但从 ReadyQueue 中随机选择 Warp。

    @param RandomSeed: 用于可重现性的种子。None = 系统熵。
    @return: AccessRecord 列表
    """

def Reset(self):
    """清除所有队列和 Trace，为下一次运行做准备。"""
```

---

### 3.6 Instrumenter（`Instrumenter.py`）

基于 AST 的源码变换。将用户 kernel 转换为生成器。

```python
class Instrumenter:
    """
    将用户 kernel 函数转换为生成器函数，
    使其在每次内存访问和同步点 yield。
    """
```

#### 3.6.1 Transform

```python
@staticmethod
def Transform(KernelFunc):
    """
    解析 kernel 函数的 AST 并重写内存/同步操作。

    应用于 AST 的变换规则：

    ┌─────────────────────────────────────┬─────────────────────────────────────────────────────┐
    │ 用户代码                             │ 变换后代码                                           │
    ├─────────────────────────────────────┼─────────────────────────────────────────────────────┤
    │ Val = Buf[Index]                    │ Val = yield from Buf._CemuRead(Index, Ctx)           │
    │ Buf[Index] = Value                  │ yield from Buf._CemuWrite(Index, Value, Ctx)         │
    │ Ctx.SyncThreads()                   │ yield from Ctx._CemuSync()                           │
    │ Ctx.SharedArray(Size, DType)        │ Ctx.SharedArray(Size, DType)（不变——可能引发异常）     │
    │ if cond: A else: B                  │ yield from Ctx._CemuBranchEnter(N, 'if') / 'else'   │
    │ while cond: body                    │ body 开头: _CemuBranchEnter(N, 'while')              │
    │                                     │ body 末尾: _CemuBranchEnter(N, 'while_back')         │
    │ for x in iter: body                 │ body 开头: _CemuBranchEnter(N, 'for')                │
    │                                     │ body 末尾: _CemuBranchEnter(N, 'for_back')           │
    │ Buf[Idx] += Value (AugAssign)       │ yield from Buf._CemuWrite(Idx,                       │
    │                                     │   (yield from Buf._CemuRead(Idx, Ctx)) + Value, Ctx) │
    │ 算术/控制流                          │ 不变                                                │
    └─────────────────────────────────────┴─────────────────────────────────────────────────────┘

    变换后的函数成为生成器。每个 `yield from` 在 yield 点
    将控制权返回给 WarpScheduler。

    @param KernelFunc:  用户定义的 kernel（可调用）
    @return:            签名相同的生成器函数

    当 KernelFunc 不是函数时引发 TypeError。
    当 KernelFunc 不含任何内存访问、同步或分支操作时引发 TypeError。
    lambda 表达式不支持（无法获取源码）。
    """
```

---

### 3.7 DeviceReport（`Report.py`）

由 `CUDASimulator.Run()` 返回的诊断报告。

```python
class DeviceReport:
    """
    涵盖竞争条件、Warp 分支发散、
    共享内存 Bank 冲突、全局内存合并和占用率的综合报告。
    """
```

#### 3.7.1 竞争条件

```python
@property
def HasRace(self):
    """bool: 是否检测到任何竞争条件。"""

@property
def RaceDetails(self):
    """
    list[RaceRecord]: 所有检测到的竞争列表。

    RaceRecord 字段：
      - Addr:          int — 内存地址（元素索引）
      - WarpIds:       list[str] — 例如 ["Block0.Warp1", "Block2.Warp0"]
      - AccessType:    str — "ReadWrite" 或 "WriteWrite"
      - IsCrossBlock:  bool — 竞争是否跨越多个 Block
      - ValueSet:      set — Fuzzing 轮次中观察到的值集合
                         （Deterministic 模式为 None）
      - Confirmed:     bool — 跨轮值比较是否确认竞争；
                         仅 Trace 检测则为 False

    无竞争时为空列表。
    """
```

#### 3.7.2 发散

```python
@property
def DivergenceRate(self):
    """
    float: 发散分支占总分支的比例（0.0 ~ 1.0）。

    当同一 Warp 中的线程走不同路径时，该分支称为"发散"。
    按每 Warp 计算，然后对所有 Warp 取平均。
    """
```

#### 3.7.3 Bank 冲突

```python
@property
def BankConflicts(self):
    """
    dict[int, int]: {BankId: ConflictCount}

    BankId:  0-31（共享内存有 32 个 Bank）
    ConflictCount: 在同一指令中 2+ 活动线程命中同一 Bank
                   的 Warp 级访问次数。

    仅比较同一 Warp 中线程在同一 _CemuRead/_CemuWrite
    调用期间的访问。
    """
```

#### 3.7.4 合并

```python
@property
def CoalescingRatio(self):
    """
    float: 完全合并的 Warp 级全局内存访问的比例（0.0 ~ 1.0）。

    当所有 32 个线程访问一个连续的、128 字节对齐的内存段时，
    Warp 访问被认为是"完全合并"的。
    计算公式：coalesced_accesses / total_global_accesses
    """
```

#### 3.7.5 占用率

```python
@property
def Occupancy(self):
    """
    float: 理论 SM 占用率（0.0 ~ 1.0）。

    基于每 Block 资源使用：
      - ThreadsPerBlock（来自 Launch Block=）
      - SharedMemoryPerBlock（所有 SharedArray 分配的总和）
      - MaxWarpsPerSM（模拟器配置）

    公式：
      warps_per_block = ThreadsPerBlock // WarpSize
      max_blocks_by_warps = MaxWarpsPerSM // warps_per_block
      max_blocks_by_shared = MaxSharedMemoryPerBlock // SharedMemoryPerBlock  （若 > 0）
      max_blocks = min(max_blocks_by_warps, max_blocks_by_shared)
      active_warps = max_blocks × warps_per_block
      occupancy = active_warps / MaxWarpsPerSM
    """
```

#### 3.7.6 通用统计

```python
@property
def TotalMemoryAccesses(self):
    """int: 所有 Warp 的设备内存访问总数。"""

@property
def FuzzRoundsUsed(self):
    """int: 执行的 Fuzzing 轮数（Deterministic 模式为 1）。"""

@property
def ExecutionTimestamps(self):
    """int: 总模拟时间戳滴答数（每个 yield = 1 滴答）。"""

@property
def DeviceId(self):
    """int: 产生此报告的 GPU 设备 ID（0 .. DeviceCount-1）。"""
```

---

### 3.8 分析类

#### 3.8.1 RaceDetector（`Analysis/RaceDetector.py`）

```python
class RaceDetector:
    """
    多策略竞争检测。

    策略 1 — Trace 分析：
      对每个 Block 中的每个 Epoch：
        如果 2+ 个 Warp 访问同一地址且 >=1 个写 → RaceRecord

      对跨 Block 访问（仅全局内存）：
        如果 2+ 个 Block 访问同一地址且 >=1 个写 → RaceRecord（IsCrossBlock=True）

    策略 2 — Fuzz 输出比较：
      比较每轮所有 DeviceBuffer 输出的快照。
      如果同一地址在不同轮次中有不同值 → ConfirmedRace
    """

    @staticmethod
    def FromTrace(AccessTrace, BlockCount, WarpCount):
        """
        对完整执行 Trace 运行基于 Trace 的检测。
        @return: list[RaceRecord]
        """

    @staticmethod
    def FromFuzzSnapshots(Snapshots, AccessTrace):
        """
        对每轮快照运行基于 Fuzz 的检测。
        @return: list[RaceRecord]（所有 Confirmed=True）
        """
```

#### 3.8.2 BankAnalyzer（`Analysis/BankAnalyzer.py`）

```python
class BankAnalyzer:
    """
    实时共享内存 Bank 冲突分析器。

    每次 Warp 级访问：
      bank_id = (byte_offset / element_size) % 32
      如果 Warp 中 2+ 个活动线程映射到同一 bank_id → 冲突
    """

    def RecordAccess(self, BlockId, WarpId, LaneId, BankId):
        """记录单个线程的 Bank 访问。"""

    def FlushWarp(self, WarpId):
        """
        在 Warp 指令边界调用。
        检查累积访问中的冲突，然后清除。
        @return: (bank_id, conflict_count) 每个争议 Bank
        """

    def GetResults(self):
        """@return: dict {BankId: total_conflict_count}"""
```

#### 3.8.3 CoalescingAnalyzer（`Analysis/CoalescingAnalyzer.py`）

```python
class CoalescingAnalyzer:
    """
    全局内存合并分析器。

    如果所有 32 个线程地址落在单个 128 字节对齐段内，
    则 Warp 级访问是合并的。
    """

    def RecordWarpAccess(self, Addresses):
        """
        @param Addresses: 32 个地址的列表（每 Lane 一个，-1 = 未激活）
        @return: 访问是否完全合并
        """

    def GetCoalescingRatio(self):
        """@return: float（0.0 ~ 1.0）"""
```

#### 3.8.4 DivergenceAnalyzer（`Analysis/DivergenceAnalyzer.py`）

```python
class DivergenceAnalyzer:
    """
    事后 Warp 发散分析。

    Instrumenter 在 AST 变换期间自动在每个 if/else 分支体
    开头注入 _CemuBranchEnter() 调用。BranchRecord 实例
    在执行 Trace 中被收集。

    报告构建时，BranchRecord 按 (BlockId, WarpId, BranchSite)
    分组。如果某组同时包含 'if' 和 'else' 路径，则该分支发散。
    """

    def RecordBranch(self, WarpId, ActiveMaskBefore, ActiveMaskAfter):
        """
        @param ActiveMaskBefore: int（位掩码，位 i = 分支前 Lane i 激活）
        @param ActiveMaskAfter:  int（位掩码，位 i = 分支后 Lane i 激活）
        @return: 分支是否发散（掩码已更改）
        """

    def GetDivergenceRate(self):
        """@return: float（0.0 ~ 1.0）"""
```

#### 3.8.5 OccupancyCalculator（`Analysis/OccupancyCalculator.py`）

```python
class OccupancyCalculator:
    """
    基于启动配置和资源限制的理论占用率。
    """

    @staticmethod
    def Calculate(ThreadsPerBlock, SharedMemoryPerBlock,
                  MaxWarpsPerSM=32, MaxSharedPerBlock=49152,
                  WarpSize=32):
        """
        @param ThreadsPerBlock:      BlockDimX
        @param SharedMemoryPerBlock: 每 Block 总共享内存（字节）
        @param MaxWarpsPerSM:        来自模拟器配置
        @param MaxSharedPerBlock:    来自模拟器配置
        @param WarpSize:             始终为 32
        @return:                     float 占用率（0.0 ~ 1.0）
        """
```

---

### 3.9 MultiGPUReport（`Report.py`）

多 GPU 模拟的聚合报告。当 `DeviceCount > 1` 时由 `CUDASimulator.Run()`
返回。包含每设备的 `DeviceReport` 实例。

```python
class MultiGPUReport:
    """
    多 GPU 模拟的聚合报告。

    包含每设备 DeviceReport 实例以及
    跨设备传输统计信息。
    """
```

#### 3.9.1 属性

```python
@property
def DeviceReportCount(self):
    """int: 已收集的设备报告数量。"""

@property
def TotalMemcpyBytes(self):
    """int: 通过 Memcpy 操作传输的总字节数。"""

@property
def MemcpyCount(self):
    """int: 执行的 Memcpy 操作次数。"""
```

#### 3.9.2 方法

```python
def GetDeviceReport(self, DeviceId):
    """
    获取指定设备的 DeviceReport。

    @param DeviceId: GPU 设备索引
    @return: DeviceReport
    当不存在此设备的报告时引发 KeyError。
    """

def GetDeviceIds(self):
    """
    返回执行了 kernel 的设备 ID 列表。
    @return: list[int]
    """
```

---

### 3.10 MemoryViz（`Visualizer.py`）

交互式 HTML 内存可视化。生成自包含 HTML 文件，点击列头即可动态切换 ColorMap，
无需 JavaScript 知识，无需外部依赖。

```python
class MemoryViz:
    """
    内存可视化工具。
    """
```

#### 3.10.1 View（静态方法）

```python
@staticmethod
def View(Steps, OutputPath="memory_viz.html"):
    """
    单时刻或多时刻数组可视化。

    :param Steps:
        单时刻（dict）:
          {"A": [1,2,3], "B": [4,5,6]}
        多时刻（list of dict）:
          [
            {"label": "Step0", "arrays": {"A": [1], "B": [4]}},
            {"label": "Step1", "arrays": {"A": [2], "B": [5]}},
          ]
    :param OutputPath: 输出 HTML 文件路径

    交互功能（浏览器中）:
      - 点击任意列头 → 以该列为 ColorMap 着色整行
      - 点击 Idx → 清除 ColorMap
      - 每个 Step 表格独立
      - 行背景色: hsl(240→0, 70%, 85%) = 蓝→红渐变
    """
```

---

## 4. 数据结构

### 4.1 AccessRecord

```python
class AccessRecord:
    """
    单次内存访问的记录。

    字段：
      Timestamp:   int — 全局滴答计数器
      DeviceId:    int — 拥有该内存的 GPU 设备 ID
      BlockId:     int
      WarpId:      int  （Block 内）
      LaneId:      int  （0-31，Warp 内）
      MemoryType:  str  — "global" 或 "shared"
      BufferId:    int  — 标识哪个 DeviceBuffer 或 SharedArray
      Address:     int  — 元素索引
      IsWrite:     bool — True 表示写，False 表示读
      WriteValue:  any  — 写入的值（读时为 None）
      Epoch:       int  — Block 内的 Epoch 计数器
    """
```

### 4.2 SyncRecord

```python
class SyncRecord:
    """
    当 Warp 到达 __syncthreads 时产生。

    字段：
      BlockId:  int
      WarpId:   int
      Timestamp: int
    """
```

### 4.3 RaceRecord

```python
class RaceRecord:
    """
    检测到的竞争条件。

    字段：
      Addr:          int
      WarpIds:       list[str]
      AccessType:    str  — "ReadWrite" 或 "WriteWrite"
      IsCrossBlock:  bool
      Epoch:         int  （跨 Block 时为 None）
      ValueSet:      set  （非 Fuzzing 时为 None）
      Confirmed:     bool
    """
```

### 4.4 BranchRecord

```python
class BranchRecord:
    """
    线程进入分支体（if/else）时产生。

    由调度器在执行 Trace 中收集，事后分析以计算 Warp 发散。

    字段：
      BlockId:    int
      WarpId:     int
      LaneId:     int  （0-31，Warp 内）
      BranchSite: int  — 分支点的唯一 ID
      Path:       str  — 'if' 或 'else'
      Timestamp:  int
    """
```

---

## 5. 执行模型

### 5.1 生命周期

```
┌─────────────────────────────────────────────────────────┐
│ 1. Simulator = CUDASimulator()                           │
│ 2. Buf = Simulator.Malloc(1024, DType='float32')         │
│ 3. Simulator.Launch(KernelFn, Grid=(N,), Block=(M,))    │
│ 4. Report = Simulator.Run(Deterministic=True/False,      │
│                            FuzzRounds=20)                │
│ 5. print(Report.HasRace, Report.RaceDetails, ...)        │
└─────────────────────────────────────────────────────────┘
```

### 5.2 模拟流程（Run 内部）

```
Run()
  │
  ├── Instrumenter.Transform(KernelFn)
  │     → Generator function
  │
  ├── For each BlockId in range(GridDimX):
  │     For each WarpId in range(BlockDimX // 32):
  │         For each LaneId in range(32):
  │             Ctx = KernelContext(BlockIdxX, ThreadIdxX)
  │         Gen = generator_fn(Ctx, *Args)
  │         Scheduler.AddWarp(Gen, BlockId, WarpId)
  │
  ├── （BranchRecord 实例会在每个 if/else 分支点自动产生，
  │    通过 AST 注入的 _CemuBranchEnter() 实现）
  │
  ├── If Deterministic:
  │     Trace = Scheduler.RunAll()
  │     Report = BuildReport([Trace], [Snapshot])
  │
  ├── If not Deterministic:
  │     Snapshots = []
  │     for Round in range(FuzzRounds):
  │         Scheduler.Reset()
  │         # 重新创建生成器（全新的运行）
  │         Trace = Scheduler.RunAllFuzz(Seed=Round)
  │         Snapshots.append(CopyOutputBuffers())
  │     Report = BuildReportFromFuzz(Traces, Snapshots)
  │
  └── Return Report
```

### 5.3 分支追踪

Instrumenter 在 `if`/`elif`/`else`/`while`/`for` 语句的分支体注入
`yield from Ctx._CemuBranchEnter(SiteId, Path)` 调用：

| 语句 | 注入点 | 路径名 |
|------|--------|--------|
| `if cond: A else: B` | A 开头, B 开头 | `'if'`, `'else'` |
| `while cond: body` | body 开头, body 末尾 | `'while'`, `'while_back'` |
| `for x in iter: body` | body 开头, body 末尾 | `'for'`, `'for_back'` |

`while`/`for` 在 body 末尾额外注入 `_back` 记录。如果线程完成一次迭代
后回到条件判断（继续循环），会再次产生 body 开头的记录；
如果线程退出循环，则不会。同一 warp 中 `_back` 计数不同 → 迭代次数发散。

**Counter 计数分析**（替代简单的路径集合比较）：

1. 每个 `BranchRecord` `(BlockId, WarpId, LaneId, BranchSite, Path)` 被收集
2. 每线程每分支点的 `Counter(Path → count)` 被统计
3. 按 `(BlockId, WarpId, BranchSite)` 分组，比较同一 warp 内各线程的 Counter
4. 如果任何线程的计数与其他不同 → **发散分支**
5. 缺失记录的线程视为空 Counter `()`（从未进入该分支体）

此方法可检测集合分析遗漏的发散：相同路径名但不同次数
（例如 `{'while': 5}` vs `{'while': 2}`），以及从未到达分支的线程
（空 Counter vs 非空）。

### 5.4 Epoch / 屏障语义

```
Warp Timeline (Block-local):

Epoch 0:                        Epoch 1:                  Epoch 2:
┌───────────────────┐    ┌──────────────────────┐    ┌──────────┐
│  W0: R R W R      │    │  W0: R W R R W W     │    │  W0: R   │
│  W1: W W R R      │    │  W1: W R R R W       │    │  W1: R   │
│  W2: R R W        │    │  W2: R R R W W R     │    │  W2: W   │
└───────────────────┘    └──────────────────────┘    └──────────┘
         │                          │                        │
    sync_threads()             sync_threads()           kernel end
         │                          │
    ── Barrier ──             ── Barrier ──
    All warps arrive          All warps arrive
    before any proceeds       before any proceeds

在每个 Epoch 内：
  - Warp 独立执行（由调度器交织）
  - Warp 之间无顺序保证
  - 同一地址的访问且 >=1 个写 → 竞争（Epoch 内）

不同 Epoch，同一地址 → 非竞争（屏障已排序）

Block 之间（全局内存）：
  - 所有 Block 的所有 Epoch 在时间上共存
  - Block 0 Epoch 0 和 Block 1 Epoch 5 可能同时执行
  - 同一全局地址访问且 >=1 个写 → 竞争（任何 Epoch）
```

### 5.4 Race Fuzzing 行为

```
FuzzRounds=3，每轮 = 不同的随机交织：

Round 1 (Seed=0):
  W0B0 → W0B1 → W1B0 → W1B1 → W2B0 → W0B0 → W3B0 → ...
  Result snapshot = [1, 2, 3, 4, ...]

Round 2 (Seed=1):
  W0B1 → W1B1 → W0B0 → W2B0 → W3B0 → W1B0 → W2B1 → ...
  Result snapshot = [1, 0, 3, 4, ...]

                                    ↑ Addr[1] 不同
                                    → Addr[1] 处的 ConfirmedRace

Round 3 (Seed=2):
  W1B0 → W0B0 → W2B1 → W0B1 → W3B0 → W2B0 → W1B1 → ...
  Result snapshot = [1, 0, 3, 4, ...]

比较：Addr[0] 始终为 1，Addr[1] ∈ {2, 0}，Addr[2] 始终为 3，...
→ Addr[1] 上的已确认竞争（如果 Block 不同则 IsCrossBlock=True）
```

---

### 5.5 多设备执行模型

```
CUDASimulator.Run()  (DeviceCount > 1)
  │
  ├── For each device D in 0 .. DeviceCount-1:
  │     ├── If device D has no kernel → skip
  │     ├── Internal _DeviceEngine[D]:
  │     │     ├── Instrumenter.Transform(KernelFn)
  │     │     ├── Create thread generators (all blocks)
  │     │     ├── WarpScheduler.RunAll() or RunAllFuzz()
  │     │     └── Produce DeviceReport
  │     └── Store report → DeviceReports[D]
  │
  └── Return MultiGPUReport
```

关键语义：
- 默认**顺序执行**：Device 0 先运行完毕，然后是 Device 1，依此类推
- 每个设备有**自己独立的内存空间**（不同的 DeviceBuffer 实例）
- 跨设备数据传输通过 **Memcpy()** 执行（逐元素拷贝）
- 每个设备产生**独立的诊断报告**（Bank 冲突、合并、发散、占用率）
- 缓冲区在分配时标记有 **DeviceId**；所有访问记录包含设备 ID

---

## 6. 错误处理

| 错误 | 抛出位置 | 条件 |
|-------|-----------|-----------|
| `IndexError` | `DeviceBuffer.GetItem/SetItem` | 索引越界 |
| `ValueError` | `CUDASimulator.__init__` | DeviceCount < 1 |
| `ValueError` | `CUDASimulator.Malloc` | 不支持的 DType |
| `ValueError` | `CUDASimulator.Launch` | Grid/Block 维度超出限制 |
| `ValueError` | `CUDASimulator.SetActiveDevice` | DeviceId 超出范围 |
| `ValueError` | `CUDASimulator.Memcpy` | Count 超过缓冲区大小 |
| `ValueError` | `DeviceBuffer.Fill` | 长度不匹配 |
| `TypeError` | `CUDASimulator.Launch` | KernelFn 不可调用 |
| `TypeError` | `Instrumenter.Transform` | 输入不是函数 |
| `TypeError` | `Instrumenter.Transform` | kernel 不含任何内存访问、同步或分支操作 |
| `TypeError` | `Instrumenter.Transform` | kernel 是 lambda（无法获取源码） |
| `TypeError` | `CUDASimulator.Memcpy` | Dst/Src 不是 DeviceBuffer |
| `RuntimeError` | `CUDASimulator.Run` | 没有任何设备注册 kernel |
| `RuntimeError` | `CUDASimulator.GetReport` | 尚未调用 Run |
| `RuntimeError` | `KernelContext.SharedArray` | 超过 MaxSharedMemoryPerBlock |
| `DeadlockError` | `KernelContext._CemuSync` | 不是所有线程都到达屏障 |

---

## 7. 示例：完整用法

```python
from Cemu import CUDASimulator

# 实例化
Sim = CUDASimulator()

# 分配设备内存
Data = Sim.Malloc(1024, DType='float32')
Result = Sim.Malloc(1024, DType='float32')

# 初始化数据（主机端）
Data.Fill([float(i) for i in range(1024)])

# 定义 kernel
def VectorAdd(Ctx, A, B, C):
    """逐元素向量加法：C = A + B"""
    GId = Ctx.GlobalThreadIndex
    C[GId] = A[GId] + B[GId]

# Launch
Sim.Launch(
    KernelFn=VectorAdd,
    Grid=(32,),
    Block=(32,),
    Args=(Data, Data, Result)  # C = A + A，演示用
)

# 使用 Race Fuzzing 运行
Report = Sim.Run(Deterministic=False, FuzzRounds=10)

# 检查结果
if Report.HasRace:
    print("检测到竞争：")
    for R in Report.RaceDetails:
        print(f"  Addr={R.Addr} Warps={R.WarpIds} CrossBlock={R.IsCrossBlock}")

print(f"发散率：{Report.DivergenceRate:.2%}")
print(f"合并率：{Report.CoalescingRatio:.2%}")
print(f"占用率：{Report.Occupancy:.2%}")
```

---

## 8. 示例：多 GPU 用法

```python
from Cemu import CUDASimulator

# 实例化 2 个 GPU 设备
Sim = CUDASimulator(DeviceCount=2)

# --- Device 0 ---
Sim.SetActiveDevice(0)
A = Sim.Malloc(256, DType='float32')
C = Sim.Malloc(256, DType='float32')
A.Fill([float(i) for i in range(256)])

# --- Device 1 ---
Sim.SetActiveDevice(1)
B = Sim.Malloc(256, DType='float32')
D = Sim.Malloc(256, DType='float32')

# 跨设备拷贝：A（dev 0）→ B（dev 1）
Sim.Memcpy(B, A, Count=256)

# 定义 kernel
def ScaleKernel(Ctx, In, Out):
    GId = Ctx.GlobalThreadIndex
    Out[GId] = In[GId] * 2.0

# 在两个设备上启动
Sim.Launch(ScaleKernel, Grid=(2,), Block=(128,), Args=(A, C), DeviceId=0)
Sim.Launch(ScaleKernel, Grid=(2,), Block=(128,), Args=(B, D), DeviceId=1)

# 运行（顺序：device 0 先，然后 device 1）
Report = Sim.Run(Deterministic=True)

# 每设备诊断
for Did in Report.GetDeviceIds():
    DevReport = Report.GetDeviceReport(Did)
    print(f"--- Device {Did} ---")
    print(f"  合并率：{DevReport.CoalescingRatio:.2%}")
    print(f"  占用率：{DevReport.Occupancy:.2%}")
    print(f"  访问数：{DevReport.TotalMemoryAccesses}")
```

*API 文档 v1.3 结束*
