# ============================================================
# CEMU CoalescingAnalyzer — Global Memory Coalescing Analysis
# CEMU 合并访问分析器 — 全局内存合并访问分析
# ============================================================
# 在 CUDA 中，当 warp 中所有 32 个线程访问连续的、128 字节对齐
# 的内存段时，硬件可以合并为一次内存事务。否则需要多次事务。
# In CUDA, when all 32 threads in a warp access a contiguous,
# 128-byte aligned segment, the hardware coalesces into one transaction.


class CoalescingAnalyzer:
    """
    Global memory coalescing analyzer.
    全局内存合并访问分析器。
    
    A warp-level access is "fully coalesced" if all 32 thread addresses
    fall within a single 128-byte aligned segment.
    Warp 级访问"完全合并"当所有 32 个线程地址落在同一个 128 字节对齐段内。
    
    计算公式 | Formula:
      segment_base = (min_address // 32) * 32  （32 个元素 × 4 字节 = 128 字节）
      coalesced = max_address - min_address < 32
    """

    def __init__(self):
        self._TotalAccesses = 0      # warp 级全局访问总数 | Total warp accesses
        self._CoalescedAccesses = 0  # 完全合并的次数 | Fully coalesced count

    def RecordWarpAccess(self, Addresses):
        """
        记录一次 warp 级全局内存访问并判断是否合并。
        Record a warp-level global memory access and check coalescing.
        
        :param Addresses: list of 32 int（每个 Lane 的地址，-1 表示该 Lane 未激活）
        :return: True 如果访问完全合并 | True if fully coalesced
        """
        # 过滤掉未激活的 Lane（值为 -1）
        # Filter out inactive lanes (value = -1)
        ActiveAddrs = [a for a in Addresses if a >= 0]
        if not ActiveAddrs:
            return True  # 无活跃线程，视为合并 | No active threads, treat as coalesced

        self._TotalAccesses += 1

        # 检查所有活跃地址是否在同一个 128 字节（32 个 float）段内
        # Check if all active addresses are within the same 128-byte (32 floats) segment
        # 由于地址是 element_index（每个 4 字节），32 = 128/4
        MinAddr = min(ActiveAddrs)
        MaxAddr = max(ActiveAddrs)

        # 段基址 = (min_addr // 32) * 32 | Segment base aligned to 32 elements
        SegBase = (MinAddr // 32) * 32
        SegEnd = SegBase + 32  # 段结束 = 基址 + 32 | Segment end (exclusive)

        # 如果所有地址都在同一段内 → 合并
        # If all addresses fall within the same segment → coalesced
        if MinAddr >= SegBase and MaxAddr < SegEnd:
            self._CoalescedAccesses += 1
            return True
        return False

    def GetCoalescingRatio(self):
        """
        返回合并比例 (0.0 ~ 1.0)。
        
        :return: float 合并比例
        """
        if self._TotalAccesses == 0:
            return 1.0
        return self._CoalescedAccesses / self._TotalAccesses

    def GetCoalescedCount(self):
        """返回已合并的 warp 访问次数 | Return coalesced count"""
        return self._CoalescedAccesses

    def GetTotalAccesses(self):
        """返回总 warp 访问次数 | Return total warp accesses"""
        return self._TotalAccesses
