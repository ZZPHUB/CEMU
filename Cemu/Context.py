# ============================================================
# CEMU Context Module
# CEMU 上下文模块
# ============================================================
# 定义 KernelContext（每线程执行上下文）和 DeadlockError
# Defines KernelContext (per-thread execution context) and DeadlockError

from Cemu.Memory import SharedMemoryManager, SyncRecord, BranchRecord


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
                 SharedMemoryManager):
        """
        :param BlockIdxX:           Block 在 Grid 中的索引 | Block index within grid
        :param ThreadIdxX:          线程在 Block 中的索引 | Thread index within block
        :param BlockDimX:           每 Block 的线程数 | Threads per block
        :param GridDimX:            Block 数量 | Number of blocks
        :param SharedMemoryManager: SharedMemoryManager 实例，管理共享内存缓存和 BankAnalyzer
        """
        self._BlockIdxX = BlockIdxX
        self._ThreadIdxX = ThreadIdxX
        self._BlockDimX = BlockDimX
        self._GridDimX = GridDimX
        self._SharedMemoryManager = SharedMemoryManager
        self._Epoch = 0
        self._WarpId = ThreadIdxX // 32
        self._LaneId = ThreadIdxX % 32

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

        :param Size:   元素数量 | Number of elements
        :param DType:  元素数据类型 | Element dtype
        :return:       SharedArray 实例 | SharedArray instance
        :raises RuntimeError: 超过最大共享内存限制 | Exceeds max shared memory limit
        """
        return self._SharedMemoryManager.GetOrCreateSharedArray(
            self._BlockIdxX, Size, DType
        )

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


