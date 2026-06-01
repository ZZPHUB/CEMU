class CoalescingAnalyzer:
    """
    Global memory coalescing analyzer.

    A warp-level access is fully coalesced if all 32 thread addresses
    fall within a single 128-byte aligned segment.

    In 1D indexing with element_size=4 bytes:
      - 128-byte segment = 32 consecutive elements
      - Aligned segment means address % 128 == 0
      - Or equivalently: element_index % 32 == 0 for the first access
    """

    def __init__(self, ElementSize=4):
        """
        @param ElementSize: Size of each element in bytes (default 4)
        """
        self.ElementSize = ElementSize
        self._TotalWarpAccesses = 0
        self._CoalescedAccesses = 0

    def RecordWarpAccess(self, Addresses):
        """
        Record a warp-level global memory access.

        @param Addresses: list of 32 element indices (one per lane, -1 = inactive lane)
        @return: bool — True if access was fully coalesced

        A warp access is fully coalesced when:
          1. All addresses fall within one 128-byte aligned segment
          2. Segments are aligned to 128-byte boundaries
        """
        # Filter out inactive lanes
        ActiveAddrs = [a for a in Addresses if a >= 0]
        if not ActiveAddrs:
            return True

        self._TotalWarpAccesses += 1

        # Compute byte addresses
        ByteAddrs = [a * self.ElementSize for a in ActiveAddrs]
        MinAddr = min(ByteAddrs)
        MaxAddr = max(ByteAddrs)

        # Check: all addresses within one 128-byte aligned segment
        SegmentStart = (MinAddr // 128) * 128
        SegmentEnd = SegmentStart + 128
        IsCoalesced = all(SegmentStart <= a < SegmentEnd for a in ByteAddrs)

        # Additional check: addresses should be contiguous
        ByteSet = set(ByteAddrs)
        ExpectedCount = (MaxAddr - MinAddr) // self.ElementSize + 1
        if len(ByteSet) != ExpectedCount:
            IsCoalesced = False

        if IsCoalesced:
            self._CoalescedAccesses += 1

        return IsCoalesced

    def GetCoalescingRatio(self):
        """
        @return: float (0.0 ~ 1.0)
        """
        if self._TotalWarpAccesses == 0:
            return 1.0
        return self._CoalescedAccesses / self._TotalWarpAccesses

    def GetCoalescedCount(self):
        return self._CoalescedAccesses

    def GetTotalCount(self):
        return self._TotalWarpAccesses
