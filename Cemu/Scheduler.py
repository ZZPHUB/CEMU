import random
from Cemu.Memory import AccessRecord, SyncRecord, BranchRecord
from Cemu.Context import DeadlockError


class WarpScheduler:
    """
    Manages a global pool of thread generators.

    Supports deterministic (round-robin) and random (fuzzing) scheduling.
    All threads from all blocks share one scheduler.
    __syncthreads() barriers are handled block-locally.
    """

    def __init__(self, MaxWarpsPerBlock=32):
        """
        @param MaxWarpsPerBlock: Maximum warps per block (for barrier tracking)
        """
        self.MaxWarpsPerBlock = MaxWarpsPerBlock
        self.ReadyQueue = []          # [(Generator, BlockId, WarpId, LaneId), ...]
        self.WaitingMap = {}          # BlockId -> {WarpId: set of (Gen, BlockId, WarpId, LaneId)}
        self.ThreadCounts = {}        # BlockId -> int (total threads in this block)
        self.WarpCounts = {}          # BlockId -> int (total warps in this block)
        self.AccessTrace = []         # list of AccessRecord
        self.Timestamp = 0
        self.Rng = random.Random(0)

    def AddThread(self, Gen, BlockId, WarpId, LaneId):
        """
        Register a thread generator into the ready queue.

        @param Gen:      Transformed kernel generator object
        @param BlockId:  Owning block ID
        @param WarpId:   Warp ID within the block
        @param LaneId:   Lane ID within the warp (0-31)
        """
        self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))

    def SetThreadCount(self, BlockId, Count):
        """Set the number of threads in a block."""
        self.ThreadCounts[BlockId] = Count
        self.WarpCounts[BlockId] = (Count + 31) // 32

    def Reset(self):
        """Clear all queues and traces for the next run."""
        self.ReadyQueue = []
        self.WaitingMap = {}
        self.AccessTrace = []
        self.Timestamp = 0

    def RunAll(self):
        """
        Execute all threads until completion using round-robin order.

        Each call to next(Gen) advances the thread past one yield from:
          - For _CemuRead/_CemuWrite: yields an AccessRecord
          - For _CemuSync: yields a SyncRecord (barrier point)

        @return: list of AccessRecord (full execution trace)
        """
        self.Timestamp = 0
        self.AccessTrace = []
        self.WaitingMap = {}

        while self.ReadyQueue:
            Gen, BlockId, WarpId, LaneId = self.ReadyQueue.pop(0)

            try:
                Record = next(Gen)
            except StopIteration:
                continue  # Thread completed

            if isinstance(Record, SyncRecord):
                self._HandleSync(Gen, BlockId, WarpId, LaneId)
            elif isinstance(Record, BranchRecord):
                Record.Timestamp = self.Timestamp
                self.Timestamp += 1
                self.AccessTrace.append(Record)
                self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))
            else:
                # AccessRecord — the memory access has already been performed
                # by _CemuRead or _CemuWrite before the yield
                Record.Timestamp = self.Timestamp
                self.Timestamp += 1
                self.AccessTrace.append(Record)
                self.ReadyQueue.append((Gen, BlockId, WarpId, LaneId))

        return self.AccessTrace

    def RunAllFuzz(self, Seed=0):
        """
        Execute all threads until completion using random warp scheduling.

        @param Seed: Random seed for reproducibility
        @return: list of AccessRecord
        """
        self.Timestamp = 0
        self.AccessTrace = []
        self.WaitingMap = {}
        self.Rng = random.Random(Seed)

        while self.ReadyQueue:
            Idx = self.Rng.randint(0, len(self.ReadyQueue) - 1)
            Gen, BlockId, WarpId, LaneId = self.ReadyQueue.pop(Idx)

            try:
                Record = next(Gen)
            except StopIteration:
                continue  # Thread completed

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
        Handle a SyncRecord: add thread to barrier waiting list.
        When ALL threads in the block arrive, resume all.
        """
        if BlockId not in self.WaitingMap:
            self.WaitingMap[BlockId] = {}

        if WarpId not in self.WaitingMap[BlockId]:
            self.WaitingMap[BlockId][WarpId] = set()

        self.WaitingMap[BlockId][WarpId].add((Gen, BlockId, WarpId, LaneId))

        # Check if ALL threads in the block have arrived at this barrier
        TotalThreadsInBlock = self.ThreadCounts.get(BlockId, 0)
        ArrivedThreads = sum(
            len(threads) for threads in self.WaitingMap[BlockId].values()
        )

        if ArrivedThreads >= TotalThreadsInBlock:
            # All threads have arrived — resume all waiting threads
            for Wid, ThreadSet in self.WaitingMap[BlockId].items():
                for Item in ThreadSet:
                    self.ReadyQueue.append(Item)
            del self.WaitingMap[BlockId]
