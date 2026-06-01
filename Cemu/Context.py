from Cemu.Memory import SharedArray, SyncRecord, BranchRecord


class DeadlockError(RuntimeError):
    """Raised when not all threads in a block reach __syncthreads()."""


class KernelContext:
    """
    Per-thread execution context.

    Provides thread indices, block indices, shared memory allocation,
    and synchronization primitives.
    """

    def __init__(self, BlockIdxX, ThreadIdxX, BlockDimX, GridDimX,
                 BankAnalyzer, MaxSharedMemoryPerBlock, SimulatorRef):
        """
        @param BlockIdxX:   Block index within grid
        @param ThreadIdxX:  Thread index within block
        @param BlockDimX:   Threads per block
        @param GridDimX:    Number of blocks
        @param BankAnalyzer: Global BankAnalyzer instance
        @param MaxSharedMemoryPerBlock: Max shared memory per block (bytes)
        @param SimulatorRef: Reference back to CUDASimulator (for shared state)
        """
        self._BlockIdxX = BlockIdxX
        self._ThreadIdxX = ThreadIdxX
        self._BlockDimX = BlockDimX
        self._GridDimX = GridDimX
        self._BankAnalyzer = BankAnalyzer
        self._MaxSharedMemoryPerBlock = MaxSharedMemoryPerBlock
        self._SimulatorRef = SimulatorRef
        self._Epoch = 0
        self._WarpId = ThreadIdxX // 32
        self._LaneId = ThreadIdxX % 32
        self._SharedAllocations = []  # Track for occupancy calculation

    @property
    def ThreadIdxX(self):
        """Thread index within block (0 .. BlockDimX-1)."""
        return self._ThreadIdxX

    @property
    def BlockIdxX(self):
        """Block index within grid (0 .. GridDimX-1)."""
        return self._BlockIdxX

    @property
    def BlockDimX(self):
        """Number of threads per block."""
        return self._BlockDimX

    @property
    def GridDimX(self):
        """Number of blocks."""
        return self._GridDimX

    @property
    def GlobalThreadIndex(self):
        """
        Global 1D thread index.
        Computed as: BlockIdxX * BlockDimX + ThreadIdxX
        """
        return self._BlockIdxX * self._BlockDimX + self._ThreadIdxX

    @property
    def WarpId(self):
        """Warp index within block. Computed as: ThreadIdxX // 32."""
        return self._WarpId

    @property
    def LaneId(self):
        """Thread position within its warp (0-31). Computed as: ThreadIdxX % 32."""
        return self._LaneId

    def SharedArray(self, Size, DType='float32'):
        """
        Declare per-block shared memory. Returns a SharedArray instance.

        All threads in the same block share the SAME SharedArray instance.
        The instance is cached in the SimulatorRef's block-level cache.

        @param Size:   Number of elements
        @param DType:  Element dtype
        @return:       SharedArray

        Raises RuntimeError if total shared memory exceeds MaxSharedMemoryPerBlock.
        """
        ElementSize = 4
        TotalBytes = Size * ElementSize

        # Use block-level cache so all threads share the same SharedArray
        Cache = self._SimulatorRef._GetSharedArrayCache(self._BlockIdxX)
        CacheKey = (Size, DType)
        if CacheKey in Cache:
            return Cache[CacheKey]

        # Check memory limit
        CurrentTotal = self._SimulatorRef._GetBlockSharedBytes(self._BlockIdxX)
        if CurrentTotal + TotalBytes > self._MaxSharedMemoryPerBlock:
            raise RuntimeError(
                f"Shared memory limit exceeded: {CurrentTotal + TotalBytes} > "
                f"{self._MaxSharedMemoryPerBlock}"
            )

        SA = SharedArray(
            Size=Size, DType=DType,
            BlockId=self._BlockIdxX,
            BankAnalyzer=self._BankAnalyzer,
            ElementSize=ElementSize,
            DeviceId=self._SimulatorRef._DeviceId,
        )
        Cache[CacheKey] = SA
        self._SimulatorRef._AddBlockSharedBytes(self._BlockIdxX, TotalBytes)
        return SA

    def SyncThreads(self):
        """
        Block-wide synchronization barrier.

        The Instrumenter transforms this into _CemuSync(), which yields a
        SyncRecord to the scheduler.

        Raises DeadlockError if not all threads reach the barrier.
        """
        raise RuntimeError(
            "SyncThreads() must be transformed by Instrumenter. "
            "Use Cemu.Instrumenter.Transform() to get the generator version."
        )

    def _CemuSync(self):
        """
        [Internal] Yields SyncRecord to scheduler.
        @yield: SyncRecord { BlockId, WarpId }
        """
        self._Epoch += 1
        yield SyncRecord(
            BlockId=self._BlockIdxX,
            WarpId=self._WarpId
        )

    def _CemuBranchEnter(self, BranchSite, Path):
        """
        [Internal] Yields BranchRecord to scheduler for divergence tracking.

        Called by Instrumenter-injected code at each if/else branch point.
        @param BranchSite: int — unique ID for this branch point
        @param Path:       str — 'if' or 'else'
        @yield: BranchRecord
        """
        yield BranchRecord(
            BlockId=self._BlockIdxX,
            WarpId=self._WarpId,
            LaneId=self._LaneId,
            BranchSite=BranchSite,
            Path=Path,
        )

    def GetTotalSharedMemoryBytes(self):
        """Return total shared memory allocated so far (in bytes)."""
        Total = 0
        for Size, DType in self._SharedAllocations:
            ElemSize = 8 if DType in ('float64', 'int64') else 4
            Total += Size * ElemSize
        return Total
