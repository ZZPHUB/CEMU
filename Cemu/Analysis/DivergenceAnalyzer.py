# ============================================================
# CEMU DivergenceAnalyzer — Warp Divergence Tracking
# CEMU Warp 发散分析器 — Warp 分支发散追踪
# ============================================================
# 当同一 warp 中的线程走不同分支（if vs else）时发生 warp 发散。
# Warp divergence occurs when threads in the same warp take different branches.
#
# 当前实现由 Instrumenter 注入 _CemuBranchEnter() 调用，运行时收集
# BranchRecord，事后在 _BuildReport 中分析（不直接使用此类的 RecordBranch）。
# Current implementation uses Instrumenter-injected _CemuBranchEnter() calls,
# collects BranchRecords at runtime, and analyzes post-hoc in _BuildReport.


class DivergenceAnalyzer:
    """
    Post-execution warp divergence analysis.
    事后 Warp 发散分析。
    
    The Instrumenter injects _CemuBranchEnter() calls at each if/else
    branch body during AST transformation. BranchRecords are collected
    in the execution trace. During report building, they are grouped by
    (BlockId, WarpId, BranchSite). If a group has both 'if' and 'else' → divergence.
    
    Instrumenter 在 AST 变换期间自动在每个 if/else 分支体开头注入
    _CemuBranchEnter() 调用。BranchRecord 在执行 Trace 中被收集。
    报告构建时按 (BlockId, WarpId, BranchSite) 分组，
    如果同组同时出现 'if' 和 'else' → 发散。
    """

    def __init__(self):
        self._TotalBranches = 0         # 总分支数 | Total branches
        self._DivergentBranches = 0     # 发散分支数 | Divergent branches
        self._WarpBranchData = {}       # 每 Warp 的分支数据（未使用）| Per-warp branch data (unused)

    def RecordBranch(self, WarpId, ActiveMaskBefore, ActiveMaskAfter):
        """
        [遗留接口] 通过位掩码记录分支发散。
        [Legacy] Record branch divergence via bitmask.
        
        :param WarpId:           Warp 标签 "Block0.Warp1"
        :param ActiveMaskBefore: 分支前活跃线程位掩码 | Active mask before branch
        :param ActiveMaskAfter:  分支后活跃线程位掩码 | Active mask after branch
        :return: True if divergent
        """
        self._TotalBranches += 1
        IsDivergent = ActiveMaskBefore != ActiveMaskAfter
        if IsDivergent:
            self._DivergentBranches += 1
        return IsDivergent

    def RecordBranchSimple(self, WarpId):
        """[遗留] 简单分支记录 | [Legacy] Simple branch record"""
        self._TotalBranches += 1

    def MarkDivergent(self, WarpId):
        """[遗留] 标记发散 | [Legacy] Mark as divergent"""
        self._DivergentBranches = min(self._DivergentBranches + 1, self._TotalBranches)

    def GetDivergenceRate(self):
        """返回发散率 (0.0 ~ 1.0) | Return divergence rate"""
        if self._TotalBranches == 0:
            return 0.0
        return self._DivergentBranches / self._TotalBranches

    def GetTotalBranches(self):
        return self._TotalBranches

    def GetDivergentBranches(self):
        return self._DivergentBranches
