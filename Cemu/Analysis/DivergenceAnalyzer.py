class DivergenceAnalyzer:
    """
    Tracks warp divergence at branch points.

    A branch point is identified during AST transformation.
    Each branch site records active_thread_mask (32-bit bitmap).
    If the mask changes within a warp during a branch → divergence.
    """

    def __init__(self):
        self._TotalBranches = 0
        self._DivergentBranches = 0
        self._WarpBranchData = {}  # (BlockId, WarpId) -> list of (mask_before, mask_after)

    def RecordBranch(self, WarpId, ActiveMaskBefore, ActiveMaskAfter):
        """
        Record a branch instruction for a warp.

        @param WarpId:          str — "Block0.Warp1"
        @param ActiveMaskBefore: int — bitmask before branch (bit i = lane i active)
        @param ActiveMaskAfter:  int — bitmask after branch (bit i = lane i active)
        @return: bool — True if branch was divergent (mask changed)
        """
        self._TotalBranches += 1
        IsDivergent = ActiveMaskBefore != ActiveMaskAfter
        if IsDivergent:
            self._DivergentBranches += 1
        return IsDivergent

    def RecordBranchSimple(self, WarpId):
        """
        Simple divergence record: mark a branch as possibly divergent.
        Called during AST branch instrumentation.
        """
        self._TotalBranches += 1

    def MarkDivergent(self, WarpId):
        """
        Mark the most recent branch for this warp as divergent.
        """
        self._DivergentBranches = min(self._DivergentBranches + 1, self._TotalBranches)

    def GetDivergenceRate(self):
        """
        @return: float (0.0 ~ 1.0)
        """
        if self._TotalBranches == 0:
            return 0.0
        return self._DivergentBranches / self._TotalBranches

    def GetTotalBranches(self):
        return self._TotalBranches

    def GetDivergentBranches(self):
        return self._DivergentBranches
