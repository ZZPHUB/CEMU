# ============================================================
# CEMU BankAnalyzer — Shared Memory Bank Conflict Detection
# CEMU Bank 冲突分析器 — 共享内存 Bank 冲突检测
# ============================================================
# 共享内存有 32 个 Bank，每 Bank 4 字节宽。
# Shared memory has 32 banks, each 4 bytes wide.
#
# bank_id = (byte_offset) % 32 = (element_index * element_size) % 32
# 如果同一 warp 的多个线程在同一指令中访问同一 Bank → Bank 冲突。
# If multiple threads in the same warp access the same bank → bank conflict.
#
# Bank 冲突导致访问串行化（而非并行），降低性能。
# Bank conflicts serialize accesses (instead of parallel), degrading performance.


class BankAnalyzer:
    """
    Real-time shared memory bank conflict analyzer.
    实时共享内存 Bank 冲突分析器。
    
    Records per-warp access patterns and detects when multiple lanes
    hit the same bank in the same instruction.
    记录每 Warp 的访问模式，检测同一指令中多个 Lane 命中同一 Bank 的情况。
    """

    def __init__(self):
        # _AccessMap: WarpId (全局唯一) → {BankId: set of LaneIds}
        # 记录每个 warp 在当前指令中每个 bank 被哪些 lane 访问
        # Records which lanes accessed which banks in the current instruction per warp
        self._AccessMap = {}
        # _Results: BankId → 冲突总次数 | BankId → total conflict count
        self._Results = {}

    def RecordAccess(self, BlockId, WarpId, LaneId, BankId):
        """
        记录一次 Bank 访问 | Record a single bank access.
        
        :param BlockId: Block 索引
        :param WarpId:  Warp 索引（Block 内）
        :param LaneId:  Lane 索引 (0-31)
        :param BankId:  访问的 Bank ID（0-31）
        """
        # 创建全局唯一的 Warp key | Create globally unique warp key
        WarpKey = f"{BlockId}.{WarpId}"
        if WarpKey not in self._AccessMap:
            self._AccessMap[WarpKey] = {}
        WarpAccess = self._AccessMap[WarpKey]

        if BankId not in WarpAccess:
            WarpAccess[BankId] = set()  # set() 创建空集合
        WarpAccess[BankId].add(LaneId)

        # 如果此 Bank 被 >= 2 个 Lane 访问 → 冲突
        # If this bank is accessed by >= 2 lanes → conflict
        if len(WarpAccess[BankId]) >= 2:
            self._Results[BankId] = self._Results.get(BankId, 0) + 1

    def FlushWarp(self, WarpId):
        """
        [未使用] 清除指定 Warp 的累积访问（指令边界调用）。
        [Unused] Clear accumulated accesses for a warp (called at instruction boundary).
        
        :param WarpId: 全局 Warp key
        :return: dict {BankId: conflict_count}
        """
        if WarpId in self._AccessMap:
            del self._AccessMap[WarpId]

    def GetResults(self):
        """
        返回所有 Bank 冲突统计。
        Return all bank conflict statistics.
        
        :return: dict {int BankId: int conflict_count}
        """
        return dict(self._Results)

    def Reset(self):
        """清空所有记录（每轮模拟前调用）| Clear all records (called before each round)"""
        self._AccessMap = {}
        self._Results = {}
