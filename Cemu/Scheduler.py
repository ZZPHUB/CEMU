# ============================================================
# CEMU Scheduler Module — Global Thread Management
# CEMU 调度器模块 — 全局线程管理
# ============================================================
# WarpScheduler 管理所有线程生成器的执行。
# WarpScheduler manages execution of all thread generators.
#
# 核心机制：持有所有线程的生成器对象，在一个 while 循环中
# 反复 pop → next(gen) → 处理 yield 值 → push 回去，
# 实现线程间的协作式多任务。
#
# Core mechanism: holds all thread generators in a while loop,
# repeatedly pop → next(gen) → handle yield value → push back,
# implementing cooperative multitasking between threads.

import random  # 标准库：随机数生成，用于 Fuzzing 模式 | Standard library: random number generation for Fuzzing
from Cemu.Memory import AccessRecord, SyncRecord, BranchRecord
from Cemu.Context import DeadlockError


class WarpScheduler:
    """
    Manages a global pool of thread generators.
    管理全局线程生成器池。
    
    Supports deterministic (round-robin) and random (fuzzing) scheduling.
    All threads from all blocks share one scheduler instance.
    __syncthreads() barriers are handled block-locally.
    
    支持确定性（轮询）和随机（Fuzzing）调度。
    所有 Block 的所有线程共享一个调度器实例。
    __syncthreads() 屏障在 Block 级别处理。
    """

    def __init__(self, MaxWarpsPerBlock=32):
        """
        :param MaxWarpsPerBlock: 每 Block 最大 Warp 数（用于屏障跟踪）
                                  Maximum warps per block (for barrier tracking)
        """
        self.MaxWarpsPerBlock = MaxWarpsPerBlock
        
        # ReadyQueue 是一个列表，元素格式为 (Generator, BlockId, WarpId, LaneId)
        # ReadyQueue is a list of (Generator, BlockId, WarpId, LaneId) tuples
        # 这些是尚未完成且不在等待屏障的线程
        # These are threads not yet finished and not waiting at a barrier
        self.ReadyQueue = []
        
        # WaitingMap 记录在 __syncthreads() 等待的线程
        # WaitingMap records threads waiting at __syncthreads()
        # 结构与结构：BlockId -> {WarpId -> set of (Gen, BlockId, WarpId, LaneId)}
        # Structure: BlockId -> {WarpId -> set of (Gen, BlockId, WarpId, LaneId)}
        self.WaitingMap = {}
        
        # ThreadCounts[BlockId] = 该 Block 的总线程数 | Total threads in this block
        self.ThreadCounts = {}
        
        # WarpCounts[BlockId] = 该 Block 的总 Warp 数 | Total warps in this block
        self.WarpCounts = {}
        
        # AccessTrace 是完整的执行 Trace，包含 AccessRecord 和 BranchRecord
        # AccessTrace is the full execution trace, contains AccessRecord and BranchRecord
        self.AccessTrace = []
        
        # Timestamp 是全局递增计数器，每条记录得到一个唯一时间戳
        # Timestamp is a global incrementing counter, each record gets a unique timestamp
        self.Timestamp = 0
        
        # Rng 是 Python 的随机数生成器实例，用确定种子保证可重现性
        # Rng is a Python random generator instance, deterministic seed for reproducibility
        self.Rng = random.Random(0)

    def AddThread(self, Gen, BlockId, WarpId, LaneId):
        """
        将一个线程生成器注册到就绪队列。
        Register a thread generator into the ready queue.
        
        :param Gen:     变换后的 kernel 生成器对象 | Transformed kernel generator object
        :param BlockId: 所属 Block ID | Owning block ID
        :param WarpId:  Warp ID（Block 内）| Warp ID within the block
        :param LaneId:  Lane ID（Warp 内 0-31）| Lane ID within the warp
        """
        # list.append() 在列表末尾添加一个元素
        # list.append() adds an element to the end of the list
        self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))

    def SetThreadCount(self, BlockId, Count):
        """
        记录一个 Block 的线程数。
        Set the number of threads in a block.
        
        用于屏障检测：当等待线程数 >= 总线程数时，释放所有线程。
        Used for barrier detection: when waiting >= total, release all.
        
        :param BlockId: Block ID
        :param Count:   该 Block 的总线程数 | Total threads in this block
        """
        self.ThreadCounts[BlockId] = Count
        # Warp 数量 = ceil(Count / 32)，(Count + 31) // 32 是整数上取整
        # Warp count = ceil(Count / 32), (Count + 31) // 32 is integer ceiling division
        self.WarpCounts[BlockId] = (Count + 31) // 32

    def Reset(self):
        """清空所有队列和 Trace，为下一次运行做准备 | Clear for next run"""
        self.ReadyQueue = []
        self.WaitingMap = {}
        self.AccessTrace = []
        self.Timestamp = 0

    def RunAll(self):
        """
        确定性模式：轮询（Round-Robin）执行所有线程直至完成。
        Deterministic mode: execute all threads in round-robin order.
        
        每次循环 pop 队首的线程 → next(gen) 推进一次 → 根据 yield 类型处理。
        Each iteration pops front of queue → next(gen) advances once → handle by yield type.
        
        :return: list of AccessRecord — 完整的执行 Trace
        """
        self.Timestamp = 0
        self.AccessTrace = []
        self.WaitingMap = {}

        # Python 的 while 循环：条件为真时反复执行
        # Python while loop: repeats while condition is True
        # 当 ReadyQueue 为空且 WaitingMap 也为空时结束
        # Ends when ReadyQueue is empty AND WaitingMap is empty
        while self.ReadyQueue:
            # list.pop(0) 弹出并返回第 0 个元素（队列：先进先出）
            # list.pop(0) removes and returns element at index 0 (FIFO queue)
            Gen, BlockId, WarpId, LaneId = self.ReadyQueue.pop(0)

            try:
                # next(Gen) 推进生成器到下一条 yield
                # next(Gen) advances generator to the next yield
                # 生成器执行到 yield 暂停，将值通过 yield 表达式返回给调用者
                # Generator executes until yield, returns the yielded value to caller
                Record = next(Gen)
            except StopIteration:
                # 生成器执行完毕（函数 return 或没有更多 yield）
                # Generator exhausted (function returned or no more yields)
                continue  # 跳过，不重新加入 ReadyQueue | Skip, don't re-add

            # isinstance() 检查 Record 是什么类型
            # isinstance() checks the type of Record
            if isinstance(Record, SyncRecord):
                # __syncthreads()：加入屏障等待队列
                # __syncthreads(): add to barrier waiting list
                self._HandleSync(Gen, BlockId, WarpId, LaneId)
            elif isinstance(Record, BranchRecord):
                # 分支记录：打时间戳，记录到 Trace，线程继续
                # Branch record: timestamp it, log to trace, thread continues
                Record.Timestamp = self.Timestamp
                self.Timestamp += 1
                self.AccessTrace.append(Record)
                self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))
            else:
                # 默认是 AccessRecord（内存访问）
                # Default: AccessRecord (memory access)
                # 注意：实际内存读写已在 _CemuRead/_CemuWrite 中完成
                # 这里只做记录。yield 之前数据已被读取或写入。
                # Note: actual read/write already happened inside _CemuRead/_CemuWrite
                # before the yield. Here we just record.
                Record.Timestamp = self.Timestamp
                self.Timestamp += 1
                self.AccessTrace.append(Record)
                # 重新加入就绪队列，让该线程下次继续执行
                # Re-add to ready queue so this thread continues next time
                self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))

        return self.AccessTrace

    def RunAllFuzz(self, Seed=0):
        """
        Fuzzing 模式：随机顺序执行所有线程直至完成。
        Fuzzing mode: execute all threads in random order.
        
        与 RunAll 唯一不同：从 ReadyQueue 中随机选择线程，
        而非按固定顺序。用于检测数据竞争。
        Only difference from RunAll: randomly selects threads from ReadyQueue,
        instead of fixed order. Used for data race detection.
        
        :param Seed: 随机种子，相同种子产生相同顺序（可重现）
                     Random seed, same seed → same order (reproducible)
        :return: list of AccessRecord
        """
        self.Timestamp = 0
        self.AccessTrace = []
        self.WaitingMap = {}
        self.Rng = random.Random(Seed)

        while self.ReadyQueue:
            # randint(a, b) 返回 a 到 b 之间的随机整数
            # randint(a, b) returns random integer between a and b (inclusive)
            Idx = self.Rng.randint(0, len(self.ReadyQueue) - 1)
            Gen, BlockId, WarpId, LaneId = self.ReadyQueue.pop(Idx)

            try:
                Record = next(Gen)
            except StopIteration:
                continue

            if isinstance(Record, SyncRecord):
                self._HandleSync(Gen, BlockId, WarpId, LaneId)
            elif isinstance(Record, BranchRecord):
                Record.Timestamp = self.Timestamp
                self.Timestamp += 1
                self.AccessTrace.append(Record)
                self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))
            else:
                Record.Timestamp = self.Timestamp
                self.Timestamp += 1
                self.AccessTrace.append(Record)
                self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))

        return self.AccessTrace

    def _HandleSync(self, Gen, BlockId, WarpId, LaneId):
        """
        处理 __syncthreads()：将线程加入屏障等待列表。
        Handle __syncthreads(): add thread to barrier waiting list.
        
        当 Block 内所有线程都到达屏障时，全部恢复执行。
        When ALL threads in the block arrive at the barrier, resume all.
        
        :param Gen:     生成器 | Generator
        :param BlockId: Block ID
        :param WarpId:  Warp ID
        :param LaneId:  Lane ID
        """
        # 如果 Block 不在 WaitingMap 中，创建一个空字典
        # If Block not in WaitingMap, create an empty dict
        if BlockId not in self.WaitingMap:
            self.WaitingMap[BlockId] = {}

        # 如果 Warp 不在 Block 的字典中，创建一个空 set
        # If Warp not in Block's dict, create an empty set
        if WarpId not in self.WaitingMap[BlockId]:
            self.WaitingMap[BlockId][WarpId] = set()

        # 将当前线程加入等待集合
        # Add current thread to the waiting set
        self.WaitingMap[BlockId][WarpId].add((Gen, BlockId, WarpId, LaneId))

        # 计算已到达的线程总数 | Calculate total arrived threads
        # sum() 对可迭代对象求和 | sum() sums an iterable
        # len() 返回集合的大小 | len() returns the size of a set
        TotalThreadsInBlock = self.ThreadCounts.get(BlockId, 0)
        ArrivedThreads = sum(
            len(threads) for threads in self.WaitingMap[BlockId].values()
        )

        # 如果所有线程都已到达，释放它们
        # If all threads have arrived, release them all
        if ArrivedThreads >= TotalThreadsInBlock:
            # items() 返回字典的 (键, 值) 对迭代器
            # items() returns (key, value) pair iterator over dict
            for Wid, ThreadSet in self.WaitingMap[BlockId].items():
                for Item in ThreadSet:
                    # 将等待的线程全部放回就绪队列
                    # Put all waiting threads back into ready queue
                    self.ReadyQueue.append(Item)
            # del 删除字典中的键值对 | del removes a key-value pair from dict
            del self.WaitingMap[BlockId]
