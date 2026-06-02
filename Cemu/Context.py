# ============================================================
# CEMU Context Module
# CEMU 上下文模块
# ============================================================
# 定义 KernelContext（每线程执行上下文）和 DeadlockError
# Defines KernelContext (per-thread execution context) and DeadlockError

from Cemu.Memory import SharedArray, SyncRecord, BranchRecord


class DeadlockError(RuntimeError):
    """
    Raised when not all threads in a block reach __syncthreads().
    当 Block 中不是所有线程都到达 __syncthreads() 时抛出。
    
    RuntimeError 是 Python 内置异常，继承它即可
    RuntimeError is a built-in Python exception, we just inherit it
    """
    pass


class KernelContext:
    """
    Per-thread execution context passed to every kernel.
    每线程执行上下文，传递给每个 kernel。
    
    Provides thread indices, block indices, shared memory allocation,
    synchronization primitives, and branch tracking.
    提供线程索引、Block 索引、共享内存分配、同步原语和分支追踪。
    
    This is the 'Ctx' parameter in user kernel functions:
      def MyKernel(Ctx, ...):  ← Ctx is always a KernelContext instance
      def MyKernel(Ctx, ...):  ← Ctx 始终是 KernelContext 实例
    """

    def __init__(self, BlockIdxX, ThreadIdxX, BlockDimX, GridDimX,
                 BankAnalyzer, MaxSharedMemoryPerBlock, SimulatorRef):
        """
        :param BlockIdxX:              Block 在 Grid 中的索引 | Block index within grid
        :param ThreadIdxX:             线程在 Block 中的索引 | Thread index within block
        :param BlockDimX:              每 Block 的线程数 | Threads per block
        :param GridDimX:               Block 数量 | Number of blocks
        :param BankAnalyzer:           共享的 BankAnalyzer | Shared BankAnalyzer
        :param MaxSharedMemoryPerBlock: 每 Block 最大共享内存（字节）| Max shared memory per block (bytes)
        :param SimulatorRef:           引用回 DeviceEngine，用于访问共享状态 | Back-reference to DeviceEngine
        """
        self._BlockIdxX = BlockIdxX
        self._ThreadIdxX = ThreadIdxX
        self._BlockDimX = BlockDimX
        self._GridDimX = GridDimX
        self._BankAnalyzer = BankAnalyzer
        self._MaxSharedMemoryPerBlock = MaxSharedMemoryPerBlock
        self._SimulatorRef = SimulatorRef  # 指向 _DeviceEngine，用于获取缓存等 | Points to _DeviceEngine for caches
        self._Epoch = 0                    # 同步 epoch 计数器 | Synchronization epoch counter
        self._WarpId = ThreadIdxX // 32    # Warp 索引 = 线程索引 / 32 | Warp index = threadIdx / 32
        self._LaneId = ThreadIdxX % 32     # Lane 编号 = 线程索引 % 32 | Lane ID = threadIdx % 32
        self._SharedAllocations = []       # 记录共享内存分配（用于占用率计算）| Track shared memory allocations

    # @property 装饰器让方法可以像属性一样访问
    # @property decorator allows accessing the method like an attribute
    @property
    def ThreadIdxX(self):
        """线程在 Block 内的索引 (0 .. BlockDimX-1) | Thread index within block"""
        return self._ThreadIdxX

    @property
    def BlockIdxX(self):
        """Block 在 Grid 内的索引 (0 .. GridDimX-1) | Block index within grid"""
        return self._BlockIdxX

    @property
    def BlockDimX(self):
        """每 Block 的线程数 | Number of threads per block"""
        return self._BlockDimX

    @property
    def GridDimX(self):
        """Block 数量 | Number of blocks"""
        return self._GridDimX

    @property
    def GlobalThreadIndex(self):
        """
        全局 1D 线程索引 | Global 1D thread index.
        
        计算公式：BlockIdxX * BlockDimX + ThreadIdxX
        Formula: BlockIdxX * BlockDimX + ThreadIdxX
        
        示例：BlockDimX=256, BlockIdxX=1, ThreadIdxX=3
              GlobalThreadIndex = 1*256 + 3 = 259
        """
        return self._BlockIdxX * self._BlockDimX + self._ThreadIdxX

    @property
    def WarpId(self):
        """Warp 索引（Block 内）| Warp index within block = ThreadIdxX // 32"""
        return self._WarpId

    @property
    def LaneId(self):
        """Warp 内的线程位置 (0-31) | Thread position within warp = ThreadIdxX % 32"""
        return self._LaneId

    def SharedArray(self, Size, DType='float32'):
        """
        声明每 Block 共享内存，返回 SharedArray 实例。
        Declare per-block shared memory, returns a SharedArray instance.
        
        所有同一 Block 的线程共享同一个 SharedArray 实例。
        All threads in the same block share the SAME SharedArray instance.
        缓存保存在 _SimulatorRef（_DeviceEngine）中。
        Cache stored in _SimulatorRef (_DeviceEngine).
        
        :param Size:   元素数量 | Number of elements
        :param DType:  元素数据类型 | Element dtype
        :return:       SharedArray 实例 | SharedArray instance
        :raises RuntimeError: 超过最大共享内存限制 | Exceeds max shared memory limit
        """
        # 每个 float32/int32 元素 4 字节 | Each float32/int32 element is 4 bytes
        ElementSize = 4
        TotalBytes = Size * ElementSize

        # 从 _DeviceEngine 获取 Block 级别的共享数组缓存
        # Get the block-level shared array cache from _DeviceEngine
        Cache = self._SimulatorRef._GetSharedArrayCache(self._BlockIdxX)
        CacheKey = (Size, DType)
        if CacheKey in Cache:
            return Cache[CacheKey]  # 如果已存在，直接返回缓存实例 | Return cached instance if exists

        # 检查共享内存是否超限 | Check shared memory limit
        CurrentTotal = self._SimulatorRef._GetBlockSharedBytes(self._BlockIdxX)
        if CurrentTotal + TotalBytes > self._MaxSharedMemoryPerBlock:
            raise RuntimeError(
                f"Shared memory limit exceeded: {CurrentTotal + TotalBytes} > "
                f"{self._MaxSharedMemoryPerBlock}"
            )

        # 创建新的 SharedArray，记录设备 ID
        # Create new SharedArray, recording device ID
        SA = SharedArray(
            Size=Size, DType=DType,
            BlockId=self._BlockIdxX,
            BankAnalyzer=self._BankAnalyzer,
            ElementSize=ElementSize,
            DeviceId=self._SimulatorRef._DeviceId,
        )
        Cache[CacheKey] = SA                                 # 缓存 | Cache it
        self._SimulatorRef._AddBlockSharedBytes(self._BlockIdxX, TotalBytes)  # 更新内存占用 | Update memory usage
        return SA

    def SyncThreads(self):
        """
        Block 级同步屏障 | Block-wide synchronization barrier.
        
        用户 kernel 中的 Ctx.SyncThreads() 被 Instrumenter 变换为
        yield from Ctx._CemuSync()。
        The user kernel's Ctx.SyncThreads() is transformed by Instrumenter into
        yield from Ctx._CemuSync().
        
        此方法不应直接调用，仅作为 AST 变换目标。
        This method should NOT be called directly, only as AST transformation target.
        
        :raises RuntimeError: 如果未被 Instrumenter 变换 | If not transformed by Instrumenter
        """
        raise RuntimeError(
            "SyncThreads() must be transformed by Instrumenter. "
            "Use Cemu.Instrumenter.Transform() to get the generator version."
        )

    def _CemuSync(self):
        """
        [内部] 向调度器 yield SyncRecord。
        [Internal] Yields SyncRecord to scheduler.
        
        每次调用增加 Epoch 计数器（用于竞争检测中的"同 epoch"判断）。
        Each call increments the Epoch counter (for "same epoch" race detection).
        
        :yield: SyncRecord { BlockId, WarpId }
        """
        self._Epoch += 1  # 进入新 epoch | Enter a new epoch
        yield SyncRecord(
            BlockId=self._BlockIdxX,
            WarpId=self._WarpId
        )

    def _CemuBranchEnter(self, BranchSite, Path):
        """
        [内部] 向调度器 yield BranchRecord（用于发散追踪）。
        [Internal] Yields BranchRecord to scheduler (for divergence tracking).
        
        由 Instrumenter 在每个 if/else 分支体开头注入的代码调用。
        Called by Instrumenter-injected code at the start of each if/else branch body.
        
        :param BranchSite: int — 分支点唯一 ID（AST 变换时分配）| Unique branch point ID
        :param Path:       str — 'if' 或 'else' | 'if' or 'else'
        :yield:           BranchRecord { BlockId, WarpId, LaneId, BranchSite, Path }
        """
        yield BranchRecord(
            BlockId=self._BlockIdxX,
            WarpId=self._WarpId,
            LaneId=self._LaneId,
            BranchSite=BranchSite,
            Path=Path,
        )

    def GetTotalSharedMemoryBytes(self):
        """
        返回当前线程已分配的共享内存总字节数。
        Return total shared memory bytes allocated by this thread.
        
        :return: int 字节数 | int byte count
        """
        Total = 0
        # for 循环遍历所有已记录的内存分配
        # for loop iterates over all recorded memory allocations
        for Size, DType in self._SharedAllocations:
            # 64 位类型每个元素 8 字节，否则 4 字节
            # 64-bit types: 8 bytes per element, otherwise 4
            ElemSize = 8 if DType in ('float64', 'int64') else 4
            Total += Size * ElemSize
        return Total
