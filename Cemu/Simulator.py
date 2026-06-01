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

    Manages device memory, kernel launch, warp scheduling,
    and diagnostic reporting for one GPU device.
    """

    def __init__(self, MaxThreadsPerBlock=1024, MaxWarpsPerSM=32,
                 MaxSharedMemoryPerBlock=49152, DeviceId=0):
        self.MaxThreadsPerBlock = MaxThreadsPerBlock
        self.MaxWarpsPerSM = MaxWarpsPerSM
        self.MaxSharedMemoryPerBlock = MaxSharedMemoryPerBlock
        self.WarpSize = 32
        self._DeviceId = DeviceId

        self._KernelFn = None
        self._Grid = None
        self._Block = None
        self._Args = None
        self._Buffers = []
        self._LastReport = None
        self._BankAnalyzer = BankAnalyzer()

        self._BlockSharedArrays = {}
        self._BlockSharedBytes = {}

    def _GetSharedArrayCache(self, BlockId):
        if BlockId not in self._BlockSharedArrays:
            self._BlockSharedArrays[BlockId] = {}
        return self._BlockSharedArrays[BlockId]

    def _GetBlockSharedBytes(self, BlockId):
        return self._BlockSharedBytes.get(BlockId, 0)

    def _AddBlockSharedBytes(self, BlockId, Bytes):
        self._BlockSharedBytes[BlockId] = self._BlockSharedBytes.get(BlockId, 0) + Bytes

    def Malloc(self, Size, DType='float32'):
        Buf = DeviceBuffer(Size, DType, DeviceId=self._DeviceId)
        self._Buffers.append(Buf)
        return Buf

    def Launch(self, KernelFn, Grid=(1,), Block=(256,), Args=None):
        if not callable(KernelFn):
            raise TypeError(f"KernelFn must be callable, got {type(KernelFn)}")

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
        if self._KernelFn is None:
            raise RuntimeError("No kernel has been launched. Call Launch() first.")

        GridDimX = self._Grid[0]
        BlockDimX = self._Block[0]
        NumWarpsPerBlock = (BlockDimX + 31) // 32

        TransformedFn = Instrumenter.Transform(self._KernelFn)

        if Deterministic:
            Trace = self._RunRound(TransformedFn, GridDimX, BlockDimX,
                                   NumWarpsPerBlock, Seed=0)
            Report = self._BuildReport(Trace, [], GridDimX, BlockDimX)
            Report.FuzzRoundsUsed = 1
            return Report
        else:
            AllTraces = []
            AllSnapshots = []

            for RoundIdx in range(FuzzRounds):
                self._ResetBuffers()

                Trace = self._RunRound(TransformedFn, GridDimX, BlockDimX,
                                       NumWarpsPerBlock, Seed=RoundIdx, IsFuzz=True)
                AllTraces.append(Trace)

                Snap = {}
                for Buf in self._Buffers:
                    if Buf._IsMutated:
                        Snap[Buf._BufferId] = Buf.GetSnapshot()
                AllSnapshots.append(Snap)

            LastTrace = AllTraces[-1] if AllTraces else []
            Report = self._BuildReport(LastTrace, AllSnapshots, GridDimX, BlockDimX)
            Report.FuzzRoundsUsed = FuzzRounds

            FuzzRaces = RaceDetector.FromFuzzSnapshots(AllSnapshots, LastTrace)
            if FuzzRaces:
                Report.HasRace = True
                Report.RaceDetails = Report.RaceDetails + FuzzRaces

            for Trace in AllTraces:
                TraceRaces = RaceDetector.FromTrace(Trace, GridDimX, NumWarpsPerBlock)
                for TR in TraceRaces:
                    if not any(R.Addr == TR.Addr and R.WarpIds == TR.WarpIds
                               for R in Report.RaceDetails):
                        Report.RaceDetails.append(TR)
                        Report.HasRace = True

            return Report

    def _RunRound(self, TransformedFn, GridDimX, BlockDimX, NumWarpsPerBlock,
                  Seed=0, IsFuzz=False):
        self._BlockSharedArrays = {}
        self._BlockSharedBytes = {}
        self._BankAnalyzer.Reset()

        Scheduler = WarpScheduler()

        for Bid in range(GridDimX):
            Scheduler.SetThreadCount(Bid, BlockDimX)
            for Tid in range(BlockDimX):
                Wid = Tid // 32
                Lid = Tid % 32
                Ctx = KernelContext(
                    BlockIdxX=Bid,
                    ThreadIdxX=Tid,
                    BlockDimX=BlockDimX,
                    GridDimX=GridDimX,
                    BankAnalyzer=self._BankAnalyzer,
                    MaxSharedMemoryPerBlock=self.MaxSharedMemoryPerBlock,
                    SimulatorRef=self
                )
                Gen = TransformedFn(Ctx, *self._Args)
                Scheduler.AddThread(Gen, Bid, Wid, Lid)

        if IsFuzz:
            Trace = Scheduler.RunAllFuzz(Seed=Seed)
        else:
            Trace = Scheduler.RunAll()

        return Trace

    def _ResetBuffers(self):
        for Buf in self._Buffers:
            if Buf._IsMutated:
                if not hasattr(Buf, '_InitialData'):
                    Buf._InitialData = list(Buf._Data)
                Buf._Data = list(Buf._InitialData)
                Buf._IsMutated = False

    def _SaveInitialData(self):
        for Buf in self._Buffers:
            Buf._InitialData = list(Buf._Data)

    def GetReport(self):
        if self._LastReport is None:
            raise RuntimeError("No report available. Call Run() first.")
        return self._LastReport

    def _BuildReport(self, Trace, FuzzSnapshots, GridDimX, BlockDimX):
        Report = DeviceReport()

        NumWarpsPerBlock = (BlockDimX + 31) // 32

        Report.TotalMemoryAccesses = len(Trace)
        if Trace:
            Report.ExecutionTimestamps = max(r.Timestamp for r in Trace)

        # --- Divergence analysis from BranchRecords ---
        BranchGroups = {}
        for Rec in Trace:
            if isinstance(Rec, BranchRecord):
                Key = (Rec.BlockId, Rec.WarpId, Rec.BranchSite)
                if Key not in BranchGroups:
                    BranchGroups[Key] = set()
                BranchGroups[Key].add(Rec.Path)

        TotalBranches = len(BranchGroups)
        DivergentBranches = sum(1 for paths in BranchGroups.values() if len(paths) > 1)
        Report.TotalBranches = TotalBranches
        Report.DivergentBranches = DivergentBranches
        Report.DivergenceRate = (DivergentBranches / TotalBranches
                                 if TotalBranches > 0 else 0.0)

        TraceRaces = RaceDetector.FromTrace(Trace, GridDimX, NumWarpsPerBlock)
        if TraceRaces:
            Report.HasRace = True
        Report.RaceDetails = TraceRaces

        if FuzzSnapshots and len(FuzzSnapshots) >= 2:
            FuzzRaces = RaceDetector.FromFuzzSnapshots(FuzzSnapshots, Trace)
            if FuzzRaces:
                Report.HasRace = True
                Report.RaceDetails = Report.RaceDetails + FuzzRaces

        Report.BankConflicts = self._BankAnalyzer.GetResults()

        CoalesceAnalyzer = CoalescingAnalyzer()
        GlobalWarpAccesses = {}
        for Rec in Trace:
            if not isinstance(Rec, AccessRecord) or Rec.MemoryType != 'global':
                continue
            Key = (Rec.Timestamp, Rec.BlockId, Rec.WarpId)
            if Key not in GlobalWarpAccesses:
                GlobalWarpAccesses[Key] = [-1] * 32
            if 0 <= Rec.LaneId < 32:
                GlobalWarpAccesses[Key][Rec.LaneId] = Rec.Address

        for Addrs in GlobalWarpAccesses.values():
            CoalesceAnalyzer.RecordWarpAccess(Addrs)

        Report.CoalescingRatio = CoalesceAnalyzer.GetCoalescingRatio()
        Report.CoalescedCount = CoalesceAnalyzer.GetCoalescedCount()
        Report.TotalGlobalAccesses = len(GlobalWarpAccesses)

        SharedBytes = 0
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

    Manages one or more GPU devices. Each device has independent memory,
    scheduler, and diagnostic reporting.

    When DeviceCount=1 (default), behavior is identical to the classic
    single-GPU simulator. Run() returns a DeviceReport.

    When DeviceCount>1, Run() returns a MultiGPUReport containing
    per-device DeviceReports. Additional multi-device methods
    (SetActiveDevice, Memcpy, GetDeviceReport) become available.
    """

    def __init__(self, DeviceCount=1, MaxThreadsPerBlock=1024,
                 MaxWarpsPerSM=32, MaxSharedMemoryPerBlock=49152):
        if DeviceCount < 1:
            raise ValueError(f"DeviceCount must be >= 1, got {DeviceCount}")

        self._DeviceCount = DeviceCount
        self._ActiveDevice = 0
        self._Engines = []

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
        """int: Number of GPU devices managed by this simulator."""
        return self._DeviceCount

    @property
    def WarpSize(self):
        """int: Warp size (always 32)."""
        return 32

    def SetActiveDevice(self, DeviceId):
        """Switch the active device for subsequent Malloc/Launch calls."""
        if DeviceId < 0 or DeviceId >= self._DeviceCount:
            raise ValueError(
                f"DeviceId {DeviceId} out of range [0, {self._DeviceCount})"
            )
        self._ActiveDevice = DeviceId

    def GetActiveDevice(self):
        """Return the current active device ID."""
        return self._ActiveDevice

    def GetDevice(self, DeviceId):
        """Access the underlying per-device engine (advanced use)."""
        if DeviceId < 0 or DeviceId >= self._DeviceCount:
            raise ValueError(
                f"DeviceId {DeviceId} out of range [0, {self._DeviceCount})"
            )
        return self._Engines[DeviceId]

    def Malloc(self, Size, DType='float32'):
        """
        Allocate a device-side global memory buffer on the active device.

        @param Size:   Number of elements
        @param DType:  Data type string ('float32', 'int32', 'float64', 'int64')
        @return:       DeviceBuffer instance bound to the active device
        """
        return self._Engines[self._ActiveDevice].Malloc(Size, DType)

    def Memcpy(self, Dst, Src, Count=None):
        """
        Copy data between two DeviceBuffers (cross-device or same-device).

        @param Dst:    Destination DeviceBuffer
        @param Src:    Source DeviceBuffer
        @param Count:  Number of elements to copy (None = min of both sizes)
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
        Register a kernel on a specific device.

        @param KernelFn:  Python function (user kernel)
        @param Grid:      Tuple (GridDimX,) — number of blocks
        @param Block:     Tuple (BlockDimX,) — threads per block
        @param Args:      List of arguments passed to KernelFn
        @param DeviceId:  Target device (None = active device)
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
        Execute kernels on all devices.

        Each device with a registered kernel runs to completion in order
        (device 0, then device 1, ...).

        @param Deterministic:  True = round-robin, False = random fuzzing
        @param FuzzRounds:     Fuzzing rounds (when Deterministic=False)
        @return:               DeviceReport (DeviceCount=1)
                                or MultiGPUReport (DeviceCount>1)
        """
        Reports = []
        for engine in self._Engines:
            if engine._KernelFn is not None:
                Reports.append(engine.Run(Deterministic, FuzzRounds))

        if self._DeviceCount == 1:
            self._LastReport = Reports[0] if Reports else None
            return self._LastReport

        mdr = MultiGPUReport()
        for i, r in enumerate(Reports):
            mdr.AddDeviceReport(i, r)
        self._LastReport = mdr
        return mdr

    def GetReport(self):
        """
        Return the report from the most recent Run() call.

        @return: DeviceReport (DeviceCount=1)
                  or MultiGPUReport (DeviceCount>1)
        """
        if self._LastReport is None:
            raise RuntimeError("No report available. Call Run() first.")
        return self._LastReport

    def GetDeviceReport(self, DeviceId):
        """
        Return the DeviceReport for a specific device.

        When DeviceCount=1, GetDeviceReport(0) is equivalent to GetReport().

        @param DeviceId: GPU device index
        @return: DeviceReport
        """
        if self._DeviceCount == 1:
            return self.GetReport()
        report = self.GetReport()
        return report.GetDeviceReport(DeviceId)
