from collections import defaultdict


class BankAnalyzer:
    """
    Real-time shared memory bank conflict analyzer.

    On each warp-level access:
      bank_id = (byte_offset / element_size) % 32
      If 2+ active threads in the warp map to the same bank_id → conflict
    """

    def __init__(self, ElementSize=4):
        """
        @param ElementSize: Size of each element in bytes (default 4 for float32/int32)
        """
        self.ElementSize = ElementSize
        self._PendingAccesses = defaultdict(list)  # (BlockId, WarpId) -> [(LaneId, BankId)]
        self._ConflictCounts = defaultdict(int)    # BankId -> total conflicts
        self._TotalWarpAccesses = 0
        self._TotalConflicts = 0

    def RecordAccess(self, BlockId, WarpId, LaneId, Index):
        """
        Record a single thread's bank access.

        @param BlockId: int
        @param WarpId:  int
        @param LaneId:  int (0-31)
        @param Index:   int — element index within shared array
        """
        BankId = (Index * self.ElementSize // 4) % 32
        Key = (BlockId, WarpId)
        self._PendingAccesses[Key].append((LaneId, BankId))

    def FlushWarp(self, BlockId, WarpId):
        """
        Called at warp instruction boundary (after a _CemuRead or _CemuWrite).
        Checks for conflicts among accumulated accesses, then clears.

        @param BlockId: int
        @param WarpId:  int
        @return: dict {BankId: conflict_count} for contested banks this flush
        """
        Key = (BlockId, WarpId)
        Accesses = self._PendingAccesses.pop(Key, [])
        if not Accesses:
            return {}

        # Count threads per bank
        BankThreads = defaultdict(set)
        for LaneId, BankId in Accesses:
            BankThreads[BankId].add(LaneId)

        FlushConflicts = {}
        for BankId, Lanes in BankThreads.items():
            if len(Lanes) >= 2:
                ConflictCount = len(Lanes) - 1  # N-1 conflicts for N threads on same bank
                self._ConflictCounts[BankId] += ConflictCount
                FlushConflicts[BankId] = ConflictCount
                self._TotalConflicts += ConflictCount

        self._TotalWarpAccesses += 1
        return FlushConflicts

    def GetResults(self):
        """
        @return: dict {BankId: total_conflict_count}
        """
        return dict(self._ConflictCounts)

    def GetConflictRate(self):
        """
        @return: float — average conflicts per warp-level access
        """
        if self._TotalWarpAccesses == 0:
            return 0.0
        return self._TotalConflicts / self._TotalWarpAccesses

    def Reset(self):
        """Reset all accumulated statistics."""
        self._PendingAccesses = defaultdict(list)
        self._ConflictCounts = defaultdict(int)
        self._TotalWarpAccesses = 0
        self._TotalConflicts = 0
