# ============================================================
# CEMU Memory Module
# CEMU 内存模块
# ============================================================
# 本模块定义了所有内存相关的数据结构：
# This module defines all memory-related data structures:
#   - AccessRecord  : 单次内存访问记录 | Record of a single memory access
#   - SyncRecord    : warp 到达 __syncthreads 时产生 | Emitted when warp reaches barrier
#   - BranchRecord  : 线程进入 if/else 分支时产生 | Emitted on branch entry (divergence tracking)
#   - DeviceBuffer  : 模拟 GPU 全局内存 | Simulated GPU global memory
#   - SharedArray   : 模拟每 Block 共享内存 | Simulated per-block shared memory

from Cemu.Analysis.BankAnalyzer import BankAnalyzer


class AccessRecord:
    """
    Record of a single memory access.
    单次内存访问的记录。
    
    Every read/write to DeviceBuffer or SharedArray generates one AccessRecord,
    which is collected by the WarpScheduler in the execution trace.
    每次对 DeviceBuffer 或 SharedArray 的读/写都会产生一个 AccessRecord，
    由 WarpScheduler 收集到执行 Trace 中。
    """

    # __init__ 是 Python 的构造方法，在创建对象时自动调用
    # __init__ is Python's constructor method, called automatically when creating an object
    def __init__(self, BlockId, WarpId, LaneId, MemoryType, BufferId,
                 Address, IsWrite, WriteValue=None, Epoch=0, Timestamp=0,
                 DeviceId=0):
        """
        :param BlockId:     Block 在 Grid 中的索引 | Block index within grid
        :param WarpId:      Warp 在 Block 中的索引 | Warp index within block
        :param LaneId:      Lane 在 Warp 中的位置 (0-31) | Lane position within warp
        :param MemoryType:  内存类型 "global" 或 "shared" | Memory type "global" or "shared"
        :param BufferId:    缓冲区唯一标识 | Unique buffer identifier
        :param Address:     元素索引（不是字节地址） | Element index (not byte address)
        :param IsWrite:     True=写, False=读 | True=write, False=read
        :param WriteValue:  写入的值（读时为 None） | Written value (None for reads)
        :param Epoch:       Block 内的 epoch 计数器 | Epoch counter within the block
        :param Timestamp:   全局时间戳，由调度器赋值 | Global timestamp, assigned by scheduler
        :param DeviceId:    所属 GPU 设备 ID | Owning GPU device ID
        """
        # self 指向刚创建的对象实例
        # self refers to the newly created object instance
        self.Timestamp = Timestamp        # 全局时间戳 | Global tick count at access time
        self.DeviceId = DeviceId          # GPU 设备编号 | GPU device ID
        self.BlockId = BlockId            # Block 索引 | Block index
        self.WarpId = WarpId              # Warp 索引 | Warp index
        self.LaneId = LaneId              # Lane 编号 (0-31) | Lane number
        self.MemoryType = MemoryType      # 'global' 或 'shared' | 'global' or 'shared'
        self.BufferId = BufferId          # 缓冲区 ID | Buffer identifier
        self.Address = Address            # 访问的元素索引 | Element index being accessed
        self.IsWrite = IsWrite            # 是否为写操作 | Whether this is a write
        self.WriteValue = WriteValue      # 写入的值（读时=None） | Written value (None for reads)
        self.Epoch = Epoch                # Block 内 epoch | Epoch inside block

    # __repr__ 定义对象的字符串表示，print/调试时自动调用
    # __repr__ defines the object's string representation, used by print/debug
    def __repr__(self):
        # 三目表达式：如果 IsWrite=True 显示 W，否则显示 R
        # Ternary: if IsWrite=True show W, otherwise show R
        RW = "W" if self.IsWrite else "R"
        # f-string：在字符串中嵌入变量，{...} 会被替换为变量值
        # f-string: embeds variables in strings, {...} gets replaced by variable values
        return (f"AccessRecord(D{self.DeviceId}B{self.BlockId}W{self.WarpId}"
                f"L{self.LaneId} {RW} addr={self.Address} type={self.MemoryType} "
                f"epoch={self.Epoch} ts={self.Timestamp})")


class SyncRecord:
    """
    Yielded when a warp reaches __syncthreads.
    当 warp 到达 __syncthreads 时产生。
    
    The scheduler uses SyncRecord to implement the block-wide barrier:
    all threads must arrive before any thread proceeds.
    调度器用 SyncRecord 实现 Block 级屏障：
    所有线程必须全部到达，任一线程才能继续执行。
    """

    def __init__(self, BlockId, WarpId):
        """
        :param BlockId: Block 索引 | Block index
        :param WarpId:  Warp 索引 | Warp index
        """
        self.BlockId = BlockId   # 所属 Block | Owning block
        self.WarpId = WarpId     # 所属 Warp | Owning warp

    def __repr__(self):
        return f"SyncRecord(Block{self.BlockId} Warp{self.WarpId})"


class BranchRecord:
    """
    Yielded when a thread enters a branch path (if/else).
    线程进入分支体（if/else）时产生。
    
    Used for warp divergence tracking. Collected in the execution trace,
    then post-processed to compute divergence rate.
    用于 warp 发散追踪。由执行 Trace 收集，
    后续处理后计算发散率。
    """

    def __init__(self, BlockId, WarpId, LaneId, BranchSite, Path, Timestamp=0):
        """
        :param BlockId:    Block 索引 | Block index
        :param WarpId:     Warp 索引 | Warp index
        :param LaneId:     Lane 编号 (0-31) | Lane number
        :param BranchSite: 分支点唯一 ID（每个 if 一个 ID） | Unique branch point ID
        :param Path:       'if' 或 'else' | 'if' or 'else'
        :param Timestamp:  全局时间戳 | Global timestamp
        """
        self.Timestamp = Timestamp        # 全局时间戳 | Global tick count
        self.BlockId = BlockId            # Block 索引 | Block index
        self.WarpId = WarpId              # Warp 索引 | Warp index
        self.LaneId = LaneId              # Lane 编号 (0-31) | Lane number
        self.BranchSite = BranchSite      # 分支点 ID | Branch point identifier
        self.Path = Path                  # 分支路径 'if' 或 'else' | Branch path

    def __repr__(self):
        return (f"BranchRecord(B{self.BlockId}W{self.WarpId}L{self.LaneId} "
                f"site={self.BranchSite} path={self.Path})")


class DeviceBuffer:
    """
    Simulated device-side global memory buffer.
    模拟的设备端全局内存缓冲区。
    
    Behaves like a Python list but records all read/write accesses
    for later trace analysis. The Instrumenter transforms user kernel
    subscript syntax (buf[idx]) into _CemuRead/_CemuWrite generator calls.
    行为类似 Python 列表，但记录所有读/写访问供后续 Trace 分析。
    Instrumenter 将用户 kernel 中的下标语法 buf[idx] 变换为
    _CemuRead/_CemuWrite 生成器调用。
    """

    # 类变量：所有 DeviceBuffer 实例共享同一个计数器
    # Class variable: shared counter across ALL DeviceBuffer instances
    _NextId = 0

    def __init__(self, Size, DType='float32', DeviceId=0):
        """
        :param Size:     元素数量 | Number of elements
        :param DType:    数据类型 | Data type string
        :param DeviceId: 所属 GPU 设备 ID | Owning GPU device ID
        
        Python 中 __init__ 的第一个参数 self 指代实例本身，
        实例属性通过 self.xxx = yyy 来创建。
        In Python, __init__'s first parameter self refers to the instance.
        Instance attributes are created via self.xxx = yyy.
        """
        self._Size = Size                      # 保存元素数量（_前缀表示内部属性）
        self._DType = DType                    # 保存数据类型 | Store data type
        self._DeviceId = DeviceId              # 保存设备 ID | Store device ID
        self._BufferId = DeviceBuffer._NextId  # 分配唯一 ID | Assign unique ID
        DeviceBuffer._NextId += 1              # 类变量自增，下一个对象拿+1 | Increment class counter

        # import 可以放在函数内部，作用域限制在函数内
        # import can be placed inside a function, scope limited to the function
        import struct
        # 根据 DType 选择内部存储结构
        # Select internal storage structure based on DType
        if DType == 'float32':
            # 列表推导式：创建包含 Size 个 0.0 的列表
            # List comprehension: creates a list of Size zeros
            self._Data = [0.0] * Size
            self._ElementSize = 4
            self._PackFmt = 'f'      # struct 打包格式 | struct pack format
        elif DType == 'int32':
            self._Data = [0] * Size  # Python 整数 | Python integers
            self._ElementSize = 4
            self._PackFmt = 'i'
        elif DType == 'float64':
            self._Data = [0.0] * Size
            self._ElementSize = 8
            self._PackFmt = 'd'
        elif DType == 'int64':
            self._Data = [0] * Size
            self._ElementSize = 8
            self._PackFmt = 'q'
        else:
            # raise 抛出异常，中断程序执行
            # raise throws an exception, stopping program execution
            raise ValueError(f"Unsupported DType: {DType}")

        # 标记是否被修改过（用于 fuzzing 快照）
        # Flag whether this buffer was mutated (for fuzzing snapshots)
        self._IsMutated = False

    def GetItem(self, Index):
        """
        读取 Index 处的值。仅限主机端使用（不 yield，不是生成器）。
        Read value at Index. Host-side only (no yield, not a generator).
        
        :param Index:  整数索引（从 0 开始）| Integer index (0-based)
        :return:       Index 处的值 | Value at Index
        :raises IndexError: 索引越界时 | When index out of bounds
        """
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for buffer of size {self._Size}")
        return self._Data[Index]

    def SetItem(self, Index, Value):
        """
        在 Index 处写入 Value。仅限主机端使用。
        Write Value at Index. Host-side only.
        
        :param Index:  整数索引 | Integer index
        :param Value:  要写入的值 | Value to write
        """
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for buffer of size {self._Size}")
        self._Data[Index] = Value
        self._IsMutated = True  # 标记已修改，fuzzing 时需快照 | Mark as mutated for fuzzing snapshot

    def GetLength(self):
        """返回元素数量 | Return number of elements"""
        return self._Size

    def GetDType(self):
        """返回数据类型字符串 | Return dtype string"""
        return self._DType

    def Fill(self, Values):
        """
        批量填充缓冲区 | Bulk-fill buffer from an iterable.
        
        :param Values: 可迭代对象，长度必须匹配 | Iterable, must match buffer length
        :raises ValueError: 长度不匹配时 | When length mismatches
        """
        # list() 构造函数将任意可迭代对象转为列表
        # list() constructor converts any iterable to a list
        ValList = list(Values)
        if len(ValList) != self._Size:
            raise ValueError(
                f"Values length {len(ValList)} does not match buffer size {self._Size}"
            )
        self._Data = ValList
        self._IsMutated = True

    # Python 特殊方法：允许用 buf[i] 语法读取
    # Python special method: allows buf[i] syntax for reading
    def __getitem__(self, Key):
        return self.GetItem(Key)

    # Python 特殊方法：允许用 buf[i] = x 语法写入
    # Python special method: allows buf[i] = x syntax for writing
    def __setitem__(self, Key, Value):
        self.SetItem(Key, Value)

    def GetSnapshot(self):
        """
        返回内部数据的副本（用于 fuzzing 跨轮比较）。
        Return a copy of internal data (for cross-round fuzzing comparison).
        
        list() 创建列表的浅拷贝 | list() creates a shallow copy
        """
        return list(self._Data)

    def _CemuRead(self, Index, Ctx):
        """
        [内部] 基于生成器的读钩子。
        [Internal] Generator-based read hook.
        
        由 Instrumenter 变换后的代码调用。
        读取数据，记录 AccessRecord，yield 给调度器，然后返回值。
        Called by Instrumenter-transformed code.
        Reads data, records AccessRecord, yields to scheduler, then returns value.
        
        :param Index: 元素索引 | Element index
        :param Ctx:   线程上下文（提供 BlockId/WarpId/LaneId）| Thread context
        :yield:       AccessRecord（调度器接收）| AccessRecord (received by scheduler)
        :return:      Index 处的值 | Value at Index
        
        yield 关键字把这个函数变成生成器。
        每次调用 next() 执行到 yield 暂停，控制权回到调度器。
        The yield keyword makes this a generator function.
        Each next() call executes until yield, then returns control to the scheduler.
        """
        Value = self._Data[Index]  # 实际读取数据 | Actually read data
        # 构造访问记录对象 | Construct access record object
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='global',    # 全局内存 | Global memory
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=False,          # 这是读操作 | This is a read
            WriteValue=None,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record  # yield 暂停执行，Record 传给调度器 | Pause, send Record to scheduler
        return Value  # 恢复时返回读取的值 | When resumed, return the read value

    def _CemuWrite(self, Index, Value, Ctx):
        """
        [内部] 基于生成器的写钩子。
        [Internal] Generator-based write hook.
        
        :param Index: 元素索引 | Element index
        :param Value: 要写入的值 | Value to write
        :param Ctx:   线程上下文 | Thread context
        :yield:       AccessRecord
        """
        self._Data[Index] = Value    # 实际写入数据 | Actually write data
        self._IsMutated = True       # 标记已修改 | Mark as mutated
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='global',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=True,            # 这是写操作 | This is a write
            WriteValue=Value,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record  # yield 暂停，将记录传给调度器 | Pause, send record to scheduler
        # 写操作不需要 return 值 | Write doesn't need to return a value


class SharedArray:
    """
    Per-block shared memory with bank conflict detection.
    每 Block 的共享内存，带 Bank 冲突检测。
    
    Each block gets its own SharedArray instances.
    The BankAnalyzer tracks in real-time whether multiple threads
    in the same warp access the same bank (bank conflict).
    每个 Block 拥有自己的 SharedArray 实例。
    BankAnalyzer 实时跟踪同一 warp 中多个线程是否访问同一 Bank。
    """

    def __init__(self, Size, DType, BlockId, BankAnalyzer, ElementSize=4,
                 DeviceId=0):
        """
        :param Size:          元素数量 | Number of elements
        :param DType:         元素数据类型 | Element dtype
        :param BlockId:       所属 Block ID | Owning block ID
        :param BankAnalyzer:  共享的 BankAnalyzer 实例 | Shared BankAnalyzer instance
        :param ElementSize:   元素字节大小 | Element size in bytes
        :param DeviceId:      所属 GPU 设备 ID | Owning GPU device ID
        """
        self._Size = Size
        self._DType = DType
        self._BlockId = BlockId
        self._BankAnalyzer = BankAnalyzer
        self._ElementSize = ElementSize
        self._DeviceId = DeviceId
        self._BufferId = -1  # 共享内存不占用 Buffer ID 空间 | Shared arrays use sentinel ID
        # 三目表达式：float32 初始化为 0.0 否则初始化为 0
        # Ternary: initialize as 0.0 for float32, else 0
        self._Data = [0.0 if DType == 'float32' else 0] * Size

    def GetItem(self, Index):
        """主机端读取（不 yield）| Host-side read (no yield)"""
        if Index < 0 or Index >= self._Size:
            raise IndexError(...)
        return self._Data[Index]

    def SetItem(self, Index, Value):
        """主机端写入（不 yield）| Host-side write (no yield)"""
        if Index < 0 or Index >= self._Size:
            raise IndexError(...)
        self._Data[Index] = Value

    def GetLength(self):
        return self._Size

    def _CemuRead(self, Index, Ctx):
        """
        [内部] 生成器读 + Bank 冲突检测。
        [Internal] Generator read + bank conflict detection.
        
        Bank 冲突检测原理：
        共享内存有 32 个 Bank，每个 Bank 4 字节宽。
        bank_id = (byte_offset / element_size) % 32
        如果同一 warp 中多个线程的 bank_id 相同 → 冲突。
        Bank conflict detection:
        Shared memory has 32 banks, each 4 bytes wide.
        If multiple threads in the same warp have the same bank_id → conflict.
        """
        self._BankAnalyzer.RecordAccess(Ctx._BlockIdxX, Ctx._WarpId, Ctx._LaneId, Index)
        Value = self._Data[Index]
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='shared',   # 共享内存 | Shared memory
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=False,
            WriteValue=None,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record
        return Value

    def _CemuWrite(self, Index, Value, Ctx):
        """
        [内部] 生成器写 + Bank 冲突检测。
        [Internal] Generator write + bank conflict detection.
        """
        self._BankAnalyzer.RecordAccess(Ctx._BlockIdxX, Ctx._WarpId, Ctx._LaneId, Index)
        self._Data[Index] = Value
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='shared',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=True,
            WriteValue=Value,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record
