# ============================================================
# CEMU Simulator Module — Main Simulation Orchestrator
# CEMU 模拟器模块 — 主模拟编排器
# ============================================================
# 本模块包含两个类：
# This module contains two classes:
#   _DeviceEngine  : 内部单 GPU 执行引擎 | Internal single-GPU execution engine
#   CUDASimulator  : 对外统一的单/多 GPU 模拟器 | Public unified single/multi-GPU simulator
#
# _DeviceEngine 负责一个 GPU 设备的内存分配、kernel 发射、执行和报告生成。
# _DeviceEngine handles memory allocation, kernel launch, execution, and reporting for one GPU.
# CUDASimulator 管理 N 个 _DeviceEngine 实例，提供统一 API。
# CUDASimulator manages N _DeviceEngine instances, providing a unified API.

from collections import Counter
from Cemu.Memory import DeviceBuffer, AccessRecord, SyncRecord, BranchRecord
from Cemu.Context import KernelContext, DeadlockError
from Cemu.Instrumenter import Instrumenter
from Cemu.Scheduler import WarpScheduler
from Cemu.Report import DeviceReport, MultiGPUReport
from Cemu.Analysis.RaceDetector import RaceDetector, RaceRecord
from Cemu.Analysis.BankAnalyzer import BankAnalyzer
from Cemu.Analysis.CoalescingAnalyzer import CoalescingAnalyzer
from Cemu.Analysis.DivergenceAnalyzer import DivergenceAnalyzer
from Cemu.Analysis.OccupancyCalculator import OccupancyCalculator


class _DeviceEngine:
    """
    Internal single-GPU execution engine.
    内部单 GPU 执行引擎。
    
    Manages device memory, kernel launch, warp scheduling,
    and diagnostic reporting for ONE GPU device.
    管理一个 GPU 设备的内存、kernel 发射、warp 调度和诊断报告。
    
    This class is NOT public API. Use CUDASimulator instead.
    此类不是公开 API。请使用 CUDASimulator。
    """

    def __init__(self, MaxThreadsPerBlock=1024, MaxWarpsPerSM=32,
                 MaxSharedMemoryPerBlock=49152, DeviceId=0):
        """
        :param MaxThreadsPerBlock:   每 Block 最大线程数（默认 1024，同真实 GPU）
                                     Max threads per block
        :param MaxWarpsPerSM:        每 SM 最大 Warp 数（默认 32）
                                     Max warps per streaming multiprocessor
        :param MaxSharedMemoryPerBlock: 每 Block 最大共享内存（字节，默认 49152）
        :param DeviceId:             此引擎代表的 GPU 设备 ID
                                     GPU device ID this engine represents
        """
        self.MaxThreadsPerBlock = MaxThreadsPerBlock
        self.MaxWarpsPerSM = MaxWarpsPerSM
        self.MaxSharedMemoryPerBlock = MaxSharedMemoryPerBlock
        self.WarpSize = 32   # CUDA warp 大小固定为 32 | CUDA warp size is always 32
        self._DeviceId = DeviceId

        # 以下属性在 Launch() 时设置 | Set during Launch()
        self._KernelFn = None   # 用户 kernel 函数 | User kernel function
        self._Grid = None       # Grid 配置 (GridDimX,) | Grid configuration
        self._Block = None      # Block 配置 (BlockDimX,) | Block configuration
        self._Args = None       # kernel 参数列表 | Kernel arguments

        self._Buffers = []           # 此设备上的所有 DeviceBuffer | All DeviceBuffers on this device
        self._LastReport = None      # 上次 Run() 的结果 | Result from last Run()
        self._BankAnalyzer = BankAnalyzer()  # Bank 冲突分析器（每个设备一个）| Bank conflict analyzer (per device)

        # 共享内存缓存（Block 隔离）| Shared memory cache (per-block isolation)
        self._BlockSharedArrays = {}  # BlockId -> {(Size, DType): SharedArray}
        self._BlockSharedBytes = {}   # BlockId -> int 总字节数 | Total bytes allocated

    def _GetSharedArrayCache(self, BlockId):
        """
        获取指定 Block 的共享数组缓存字典。
        Get the shared array cache dict for a given block.
        
        :param BlockId: Block 索引
        :return: dict {(Size, DType): SharedArray}
        """
        if BlockId not in self._BlockSharedArrays:
            self._BlockSharedArrays[BlockId] = {}  # 如不存在则创建空字典
        return self._BlockSharedArrays[BlockId]

    def _GetBlockSharedBytes(self, BlockId):
        """获取指定 Block 已分配的共享内存字节数 | Get shared bytes for a block"""
        # dict.get(key, default) 返回 key 的值，不存在则返回 default
        return self._BlockSharedBytes.get(BlockId, 0)

    def _AddBlockSharedBytes(self, BlockId, Bytes):
        """增加指定 Block 的共享内存计数 | Add to a block's shared memory count"""
        self._BlockSharedBytes[BlockId] = self._BlockSharedBytes.get(BlockId, 0) + Bytes

    def Malloc(self, Size, DType='float32'):
        """
        在设备上分配全局内存缓冲区。
        Allocate a device-side global memory buffer.
        
        :param Size:   元素数量 | Number of elements
        :param DType:  数据类型 | Data type string
        :return:       DeviceBuffer 实例，绑定到此设备 | DeviceBuffer bound to this device
        """
        Buf = DeviceBuffer(Size, DType, DeviceId=self._DeviceId)
        self._Buffers.append(Buf)  # 加入设备缓冲区列表 | Add to this device's buffer list
        return Buf

    def Launch(self, KernelFn, Grid=(1,), Block=(256,), Args=None):
        """
        注册 kernel 到此设备。不立即执行。
        Register a kernel on this device. Does NOT run immediately.
        
        :param KernelFn:  用户 kernel 函数（将被 AST 变换）
        :param Grid:      元组 (GridDimX,) — Block 数量
        :param Block:     元组 (BlockDimX,) — 每 Block 线程数
        :param Args:      参数列表
        """
        if not callable(KernelFn):
            raise TypeError(f"KernelFn must be callable, got {type(KernelFn)}")

        # 从元组中取值，兼容空元组 | Extract values, handle empty tuples
        GridDimX = Grid[0] if Grid else 1
        BlockDimX = Block[0] if Block else 256

        if BlockDimX > self.MaxThreadsPerBlock:
            raise ValueError(
                f"BlockDimX {BlockDimX} exceeds MaxThreadsPerBlock {self.MaxThreadsPerBlock}"
            )

        self._KernelFn = KernelFn
        self._Grid = (GridDimX,)
        self._Block = (BlockDimX,)
        self._Args = Args if Args is not None else []

    def Run(self, Deterministic=True, FuzzRounds=20):
        """
        执行此设备上的 kernel，返回诊断报告。
        Execute the kernel on this device and return a diagnostic report.
        
        :param Deterministic: True=轮询调度, False=随机交织 Fuzzing
        :param FuzzRounds:    Fuzzing 轮数（Deterministic=False 时有效）
        :return: DeviceReport
        """
        if self._KernelFn is None:
            raise RuntimeError("No kernel has been launched. Call Launch() first.")

        GridDimX = self._Grid[0]
        BlockDimX = self._Block[0]
        NumWarpsPerBlock = (BlockDimX + 31) // 32  # 整数上取整 | Ceiling division

        # === AST 变换 kernel 函数 ===
        # 将 Buf[Idx] / SyncThreads() / if-else 变换为 yield from 生成器
        # Transform kernel: subscript ops / sync / branches become yield from generator
        TransformedFn = Instrumenter.Transform(self._KernelFn)

        if Deterministic:
            # --- 确定性模式：单轮轮询执行 ---
            Trace = self._RunRound(TransformedFn, GridDimX, BlockDimX,
                                   NumWarpsPerBlock, Seed=0)
            Report = self._BuildReport(Trace, [], GridDimX, BlockDimX)
            Report.FuzzRoundsUsed = 1
            return Report
        else:
            # --- Fuzzing 模式：多轮随机调度 ---
            AllTraces = []
            AllSnapshots = []

            for RoundIdx in range(FuzzRounds):
                # 每轮开始前重置缓冲区到初始状态
                self._ResetBuffers()

                Trace = self._RunRound(TransformedFn, GridDimX, BlockDimX,
                                       NumWarpsPerBlock, Seed=RoundIdx, IsFuzz=True)
                AllTraces.append(Trace)

                # 快照所有被写过的缓冲区
                Snap = {}
                for Buf in self._Buffers:
                    if Buf._IsMutated:
                        Snap[Buf._BufferId] = Buf.GetSnapshot()
                AllSnapshots.append(Snap)

            # 用最后一轮的 Trace 构建报告 | Build report from last round's trace
            LastTrace = AllTraces[-1] if AllTraces else []
            Report = self._BuildReport(LastTrace, AllSnapshots, GridDimX, BlockDimX)
            Report.FuzzRoundsUsed = FuzzRounds

            # Fuzz 竞争检测：比较各轮输出快照 | Cross-round output comparison
            FuzzRaces = RaceDetector.FromFuzzSnapshots(AllSnapshots, LastTrace)
            if FuzzRaces:
                Report.HasRace = True
                Report.RaceDetails = Report.RaceDetails + FuzzRaces

            # Trace 竞争检测：对所有轮次的 Trace 都运行并合并
            for Trace in AllTraces:
                TraceRaces = RaceDetector.FromTrace(Trace, GridDimX, NumWarpsPerBlock)
                for TR in TraceRaces:
                    # 避免重复添加 | Avoid duplicates
                    if not any(R.Addr == TR.Addr and R.WarpIds == TR.WarpIds
                               for R in Report.RaceDetails):
                        Report.RaceDetails.append(TR)
                        Report.HasRace = True

            return Report

    def _RunRound(self, TransformedFn, GridDimX, BlockDimX, NumWarpsPerBlock,
                  Seed=0, IsFuzz=False):
        """
        执行一轮完整的模拟。
        Execute one complete simulation round.
        
        :param TransformedFn: AST 变换后的 kernel 生成器函数
        :param GridDimX:      Block 数量
        :param BlockDimX:     每 Block 线程数
        :param NumWarpsPerBlock: 每 Block Warp 数
        :param Seed:          随机种子（Fuzzing 模式用）
        :param IsFuzz:        是否为 Fuzzing 模式
        :return: list of AccessRecord/BranchRecord — 执行 Trace
        """
        # 重置 Block 级别的共享状态 | Reset block-level shared state
        self._BlockSharedArrays = {}
        self._BlockSharedBytes = {}
        self._BankAnalyzer.Reset()

        # 创建一个新的调度器 | Create a fresh scheduler
        Scheduler = WarpScheduler()

        # 遍历所有 Block 和线程，创建生成器
        # Iterate over all blocks and threads, create generators
        for Bid in range(GridDimX):
            Scheduler.SetThreadCount(Bid, BlockDimX)
            for Tid in range(BlockDimX):
                Wid = Tid // 32          # Warp 索引 = 线程ID / 32
                Lid = Tid % 32           # Lane 索引 = 线程ID % 32
                Ctx = KernelContext(
                    BlockIdxX=Bid,
                    ThreadIdxX=Tid,
                    BlockDimX=BlockDimX,
                    GridDimX=GridDimX,
                    BankAnalyzer=self._BankAnalyzer,
                    MaxSharedMemoryPerBlock=self.MaxSharedMemoryPerBlock,
                    SimulatorRef=self     # 指向 _DeviceEngine，供 SharedArray 缓存使用
                )
                # 调用变换后的生成器函数，得到生成器对象
                # Call the transformed generator function → returns a generator object
                Gen = TransformedFn(Ctx, *self._Args)
                Scheduler.AddThread(Gen, Bid, Wid, Lid)

        # 启动调度器执行 | Start scheduler execution
        if IsFuzz:
            Trace = Scheduler.RunAllFuzz(Seed=Seed)
        else:
            Trace = Scheduler.RunAll()

        return Trace

    def _ResetBuffers(self):
        """
        Fuzzing 模式下每轮开始前重置缓冲区到初始状态。
        Reset all buffers to initial state before each fuzz round.
        """
        for Buf in self._Buffers:
            if Buf._IsMutated:
                # hasattr(obj, attr) 检查对象是否有指定属性
                # hasattr(obj, attr) checks if object has the attribute
                if not hasattr(Buf, '_InitialData'):
                    # 首次修改时保存初始数据 | Save initial data before first mutation
                    Buf._InitialData = list(Buf._Data)
                # 恢复到初始数据 | Restore to initial data
                Buf._Data = list(Buf._InitialData)
                Buf._IsMutated = False

    def _SaveInitialData(self):
        """保存所有缓冲区的初始数据（Fuzzing 重置用）| Save initial buffer state"""
        for Buf in self._Buffers:
            Buf._InitialData = list(Buf._Data)

    def GetReport(self):
        """返回最近一次 Run() 的结果 | Return the most recent report"""
        if self._LastReport is None:
            raise RuntimeError("No report available. Call Run() first.")
        return self._LastReport

    def _BuildReport(self, Trace, FuzzSnapshots, GridDimX, BlockDimX):
        """
        从执行 Trace 和 Fuzz 快照构建 DeviceReport。
        Build a DeviceReport from execution trace and fuzz snapshots.
        
        :param Trace:         list of AccessRecord/BranchRecord
        :param FuzzSnapshots: list of {BufferId: list[values]}（无 Fuzzing 时为 []）
        :param GridDimX:      Block 数量
        :param BlockDimX:     每 Block 线程数
        :return: DeviceReport
        """
        Report = DeviceReport()

        NumWarpsPerBlock = (BlockDimX + 31) // 32

        # === 通用统计 ===
        # len() 返回列表长度 | Returns list length
        Report.TotalMemoryAccesses = len(Trace)
        if Trace:
            # max() 和 lambda: 找到 Trace 中最大的 Timestamp
            # max() with key finds the element with largest Timestamp
            Report.ExecutionTimestamps = max(r.Timestamp for r in Trace)

        # === 发散分析（从 BranchRecord，基于 Counter 计数）===
        # 第 1 步：收集每线程在每个分支点的路径名计数
        # Step 1: per-thread Counter(Path→count) per branch site
        # (BlockId, WarpId, LaneId, BranchSite) → Counter('while'=5, 'while_back'=4)
        PerThreadCounts = {}
        LanesAtSite = {}  # (Bid, Wid, Site) → set of lane IDs that have records
        for Rec in Trace:
            if isinstance(Rec, BranchRecord):
                Key = (Rec.BlockId, Rec.WarpId, Rec.LaneId, Rec.BranchSite)
                if Key not in PerThreadCounts:
                    PerThreadCounts[Key] = Counter()
                PerThreadCounts[Key][Rec.Path] += 1

                SiteKey = (Rec.BlockId, Rec.WarpId, Rec.BranchSite)
                if SiteKey not in LanesAtSite:
                    LanesAtSite[SiteKey] = set()
                LanesAtSite[SiteKey].add(Rec.LaneId)

        # 第 2 步：按 (BlockId, WarpId, BranchSite) 分组，
        # 检查同一 warp 中不同线程的计数是否一致
        # Step 2: group by warp+site, compare per-thread Counter tuples
        BranchGroups = {}
        for (Bid, Wid, Lid, Site), counter in PerThreadCounts.items():
            Key = (Bid, Wid, Site)
            if Key not in BranchGroups:
                BranchGroups[Key] = set()
            # Counter → (('path', count), ...) 可排序可比较
            BranchGroups[Key].add(tuple(sorted(counter.items())))

        # 第 3 步：处理"缺少记录"的线程（未进入 if 体 / 从未进入循环）
        # Step 3: handle threads with NO records (didn't enter if body / never entered loop)
        # 如果某 warp 某 site 的活跃 lane 数 < 该 warp 应有的 lane 数，
        # 说明有些线程没有产生记录 → 添加空 Counter 代表这些线程
        for Key, lane_set in LanesAtSite.items():
            Bid, Wid, Site = Key
            # 该 warp 应有的 lane 数 | Expected lanes in this warp
            ExpectedLanes = min(32, BlockDimX - Wid * 32) if Wid * 32 < BlockDimX else 0
            if len(lane_set) < ExpectedLanes:
                BranchGroups[Key].add(())  # 空 tuple = 空 Counter

        TotalBranches = len(BranchGroups)
        # 如果同一 warp 中线程的 Counter 不一致 → 发散
        # If counters differ across threads in the same warp → divergent
        DivergentBranches = sum(1 for counters in BranchGroups.values() if len(counters) > 1)
        Report.TotalBranches = TotalBranches
        Report.DivergentBranches = DivergentBranches
        Report.DivergenceRate = (DivergentBranches / TotalBranches
                                 if TotalBranches > 0 else 0.0)

        # === 竞争检测（Trace 分析）===
        TraceRaces = RaceDetector.FromTrace(Trace, GridDimX, NumWarpsPerBlock)
        if TraceRaces:
            Report.HasRace = True
        Report.RaceDetails = TraceRaces

        # === 竞争检测（Fuzzing 输出比较）===
        if FuzzSnapshots and len(FuzzSnapshots) >= 2:
            FuzzRaces = RaceDetector.FromFuzzSnapshots(FuzzSnapshots, Trace)
            if FuzzRaces:
                Report.HasRace = True
                Report.RaceDetails = Report.RaceDetails + FuzzRaces

        # === Bank 冲突分析 ===
        Report.BankConflicts = self._BankAnalyzer.GetResults()

        # === 合并访问分析 ===
        CoalesceAnalyzer = CoalescingAnalyzer()
        GlobalWarpAccesses = {}
        for Rec in Trace:
            # 只处理 AccessRecord 中的 global 类型访问
            # Only process AccessRecord with MemoryType 'global'
            if not isinstance(Rec, AccessRecord) or Rec.MemoryType != 'global':
                continue
            # Key by (Timestamp, BlockId, WarpId) 对应一次 warp 指令
            Key = (Rec.Timestamp, Rec.BlockId, Rec.WarpId)
            if Key not in GlobalWarpAccesses:
                GlobalWarpAccesses[Key] = [-1] * 32  # 32 个 Lane 的地址，-1 表示未激活
            if 0 <= Rec.LaneId < 32:
                GlobalWarpAccesses[Key][Rec.LaneId] = Rec.Address

        for Addrs in GlobalWarpAccesses.values():
            CoalesceAnalyzer.RecordWarpAccess(Addrs)

        Report.CoalescingRatio = CoalesceAnalyzer.GetCoalescingRatio()
        Report.CoalescedCount = CoalesceAnalyzer.GetCoalescedCount()
        Report.TotalGlobalAccesses = len(GlobalWarpAccesses)

        # === 占用率计算 ===
        SharedBytes = 0  # 暂未精确追踪共享内存使用 | Not precisely tracked yet
        Report.Occupancy = OccupancyCalculator.Calculate(
            ThreadsPerBlock=BlockDimX,
            SharedMemoryPerBlock=SharedBytes,
            MaxWarpsPerSM=self.MaxWarpsPerSM,
            MaxSharedPerBlock=self.MaxSharedMemoryPerBlock,
            WarpSize=self.WarpSize
        )

        return Report


class CUDASimulator:
    """
    Unified CUDA GPU simulator for single-device and multi-device operation.
    统一的单/多 GPU CUDA 模拟器。
    
    Manages one or more GPU devices. Each device has independent memory,
    scheduler, and diagnostic reporting.
    管理一个或多个 GPU 设备。每个设备有独立内存、调度器和诊断报告。
    
    使用方式 | Usage:
      Sim = CUDASimulator()               # 单 GPU | Single GPU
      Sim = CUDASimulator(DeviceCount=2)  # 多 GPU | Multi-GPU
    
    When DeviceCount=1 (default), Run() returns a DeviceReport.
    When DeviceCount>1, Run() returns a MultiGPUReport.
    """

    def __init__(self, DeviceCount=1, MaxThreadsPerBlock=1024,
                 MaxWarpsPerSM=32, MaxSharedMemoryPerBlock=49152):
        """
        :param DeviceCount:           GPU 设备数量（默认 1，>= 1）
        :param MaxThreadsPerBlock:    每 Block 最大线程数（每设备）
        :param MaxWarpsPerSM:         每 SM 最大 Warp 数（每设备）
        :param MaxSharedMemoryPerBlock: 每 Block 最大共享内存字节（每设备）
        """
        if DeviceCount < 1:
            raise ValueError(f"DeviceCount must be >= 1, got {DeviceCount}")

        self._DeviceCount = DeviceCount
        self._ActiveDevice = 0    # 当前活动设备 ID
        self._Engines = []        # _DeviceEngine 实例列表

        # 为每个设备创建执行引擎 | Create an engine for each device
        for i in range(DeviceCount):
            engine = _DeviceEngine(
                MaxThreadsPerBlock=MaxThreadsPerBlock,
                MaxWarpsPerSM=MaxWarpsPerSM,
                MaxSharedMemoryPerBlock=MaxSharedMemoryPerBlock,
                DeviceId=i,
            )
            self._Engines.append(engine)

        self._LastReport = None

    @property
    def DeviceCount(self):
        """int: 此模拟器管理的 GPU 设备数量 | Number of GPU devices managed"""
        return self._DeviceCount

    @property
    def WarpSize(self):
        """int: Warp 大小（固定 32）| Warp size (always 32)"""
        return 32

    def SetActiveDevice(self, DeviceId):
        """
        切换后续 Malloc/Launch 调用的活动设备。
        Switch the active device for subsequent Malloc/Launch calls.
        
        :param DeviceId: GPU 设备索引 (0 ~ DeviceCount-1)
        """
        if DeviceId < 0 or DeviceId >= self._DeviceCount:
            raise ValueError(
                f"DeviceId {DeviceId} out of range [0, {self._DeviceCount})"
            )
        self._ActiveDevice = DeviceId

    def GetActiveDevice(self):
        """返回当前活动设备 ID | Return the current active device ID"""
        return self._ActiveDevice

    def GetDevice(self, DeviceId):
        """
        访问底层的每设备引擎（高级用途）。
        Access the underlying per-device engine (advanced use).
        
        :param DeviceId: GPU 设备索引
        :return: _DeviceEngine 实例
        """
        if DeviceId < 0 or DeviceId >= self._DeviceCount:
            raise ValueError(
                f"DeviceId {DeviceId} out of range [0, {self._DeviceCount})"
            )
        return self._Engines[DeviceId]

    def Malloc(self, Size, DType='float32'):
        """
        在活动设备上分配全局内存缓冲区。
        Allocate on the active device.
        
        :param Size:   元素数量
        :param DType:  数据类型
        :return:       DeviceBuffer 实例
        """
        # 委托给活动设备的引擎 | Delegate to active device's engine
        return self._Engines[self._ActiveDevice].Malloc(Size, DType)

    def Memcpy(self, Dst, Src, Count=None):
        """
        在两个 DeviceBuffer 间拷贝数据（跨设备或同设备）。
        Copy data between two DeviceBuffers (cross-device or same-device).
        
        逐元素拷贝，可处理不同设备上的缓冲区。
        Element-by-element copy, handles buffers on different devices.
        
        :param Dst:    目标 DeviceBuffer
        :param Src:    源 DeviceBuffer
        :param Count:  要拷贝的元素数（None = 取最小值）
        """
        if not isinstance(Dst, DeviceBuffer):
            raise TypeError(f"Dst must be DeviceBuffer, got {type(Dst)}")
        if not isinstance(Src, DeviceBuffer):
            raise TypeError(f"Src must be DeviceBuffer, got {type(Src)}")

        if Count is None:
            Count = min(Dst.GetLength(), Src.GetLength())
        else:
            if Count > Dst.GetLength():
                raise ValueError(f"Count {Count} exceeds Dst size {Dst.GetLength()}")
            if Count > Src.GetLength():
                raise ValueError(f"Count {Count} exceeds Src size {Src.GetLength()}")

        for i in range(Count):
            Dst.SetItem(i, Src.GetItem(i))

    def Launch(self, KernelFn, Grid=(1,), Block=(256,), Args=None, DeviceId=None):
        """
        在指定设备上注册 kernel。不立即执行。
        Register a kernel on a specific device.
        
        :param KernelFn:  Python 函数（用户 kernel）
        :param Grid:      元组 (GridDimX,) — Block 数量
        :param Block:     元组 (BlockDimX,) — 每 Block 线程数
        :param Args:      参数列表
        :param DeviceId:  目标设备（None = 活动设备）
        """
        if DeviceId is None:
            DeviceId = self._ActiveDevice
        if DeviceId < 0 or DeviceId >= self._DeviceCount:
            raise ValueError(
                f"DeviceId {DeviceId} out of range [0, {self._DeviceCount})"
            )
        self._Engines[DeviceId].Launch(KernelFn, Grid=Grid, Block=Block, Args=Args)

    def Run(self, Deterministic=True, FuzzRounds=20):
        """
        在所有设备上顺序执行 kernel。
        Execute kernels on all devices sequentially.
        
        每个有注册 kernel 的设备运行完毕后下一个才启动。
        Each device with a registered kernel runs to completion before the next begins.
        
        :param Deterministic:  True=轮询, False=随机 Fuzzing
        :param FuzzRounds:     Fuzzing 轮数
        :return:               DeviceReport（DeviceCount=1）
                               或 MultiGPUReport（DeviceCount>1）
        """
        Reports = []
        for engine in self._Engines:
            if engine._KernelFn is not None:
                Reports.append(engine.Run(Deterministic, FuzzRounds))

        if self._DeviceCount == 1:
            self._LastReport = Reports[0] if Reports else None
            return self._LastReport

        # 多设备：收集到 MultiGPUReport | Multi-device: collect into MultiGPUReport
        mdr = MultiGPUReport()
        # enumerate() 返回 (索引, 元素) 对 | enumerate() returns (index, element) pairs
        for i, r in enumerate(Reports):
            mdr.AddDeviceReport(i, r)
        self._LastReport = mdr
        return mdr

    def GetReport(self):
        """
        返回最近一次 Run() 的结果。
        Return the report from the most recent Run() call.
        
        :return: DeviceReport 或 MultiGPUReport
        """
        if self._LastReport is None:
            raise RuntimeError("No report available. Call Run() first.")
        return self._LastReport

    def GetDeviceReport(self, DeviceId):
        """
        返回指定设备的诊断报告。
        Return the DeviceReport for a specific device.
        
        DeviceCount=1 时等价于 GetReport()。
        When DeviceCount=1, GetDeviceReport(0) == GetReport().
        
        :param DeviceId: GPU 设备索引
        :return: DeviceReport
        """
        if self._DeviceCount == 1:
            return self.GetReport()
        report = self.GetReport()
        return report.GetDeviceReport(DeviceId)
