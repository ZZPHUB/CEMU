# ============================================================
# CEMU DivergenceAnalyzer — Warp Divergence Analysis
# ============================================================
# Warp divergence occurs when threads in the same warp take different branches.
# The Instrumenter injects _CemuBranchEnter() calls at each branch body during
# AST transformation. BranchRecords are collected in the execution trace.
# This analyzer post-processes the trace to compute divergence metrics.

from collections import Counter
from Cemu.Memory import BranchRecord


class DivergenceAnalyzer:
    """
    Post-execution warp divergence analysis.

    Processes BranchRecord entries from the execution trace to detect
    warp divergence. Uses per-thread Couter-based path tracking:
    within each warp, if different threads have different path counters
    at the same branch site, the branch is divergent.
    """

    @staticmethod
    def FromTrace(Trace, BlockDimX):
        """
        Analyze divergence from execution trace.

        :param Trace:     list of AccessRecord/BranchRecord
        :param BlockDimX: threads per block
        :return: dict with keys:
            TotalBranches    — total branch points encountered
            DivergentBranches — branches where warp threads diverged
            DivergenceRate   — divergent / total ratio
        """
        PerThreadCounts = {}
        LanesAtSite = {}

        for Rec in Trace:
            if isinstance(Rec, BranchRecord):
                Key = (Rec.BlockId, Rec.WarpId, Rec.LaneId, Rec.BranchSite)
                if Key not in PerThreadCounts:
                    PerThreadCounts[Key] = Counter()
                PerThreadCounts[Key][Rec.Path] += 1

                SiteKey = (Rec.BlockId, Rec.WarpId, Rec.BranchSite)
                if SiteKey not in LanesAtSite:
                    LanesAtSite[SiteKey] = set()
                LanesAtSite[SiteKey].add(Rec.LaneId)

        BranchGroups = {}
        for (Bid, Wid, Lid, Site), counter in PerThreadCounts.items():
            Key = (Bid, Wid, Site)
            if Key not in BranchGroups:
                BranchGroups[Key] = set()
            BranchGroups[Key].add(tuple(sorted(counter.items())))

        for Key, lane_set in LanesAtSite.items():
            Bid, Wid, Site = Key
            ExpectedLanes = min(32, BlockDimX - Wid * 32) if Wid * 32 < BlockDimX else 0
            if len(lane_set) < ExpectedLanes:
                BranchGroups[Key].add(())

        TotalBranches = len(BranchGroups)
        DivergentBranches = sum(1 for counters in BranchGroups.values() if len(counters) > 1)
        DivergenceRate = (DivergentBranches / TotalBranches
                          if TotalBranches > 0 else 0.0)

        return {
            'TotalBranches': TotalBranches,
            'DivergentBranches': DivergentBranches,
            'DivergenceRate': DivergenceRate,
        }
