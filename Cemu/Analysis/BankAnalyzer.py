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
    Shared memory bank conflict analyzer.
    共享内存 Bank 冲突分析器。
    """

    def __init__(self):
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
        # 使用 == 2 确保每对 (warp, bank) 只计一次，避免跨指令累加导致膨胀
        # Using == 2 ensures each (warp, bank) pair is counted once, preventing inflation
        if len(WarpAccess[BankId]) == 2:
            self._Results[BankId] = self._Results.get(BankId, 0) + 1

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
