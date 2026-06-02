# ============================================================
# CEMU OccupancyCalculator — Theoretical SM Occupancy
# CEMU 占用率计算器 — 理论 SM 占用率
# ============================================================
# SM 占用率 = 活跃 warp 数 / 最大 warp 数
# SM occupancy = active warps / max warps
#
# 受限于三个因素 | Constrained by three factors:
#   1. 每 Block 线程数 → 能产生多少 warp
#      Threads per block → how many warps it generates
#   2. 共享内存使用量 → 每 SM 能同时驻留多少 Block
#      Shared memory usage → how many blocks fit per SM
#   3. SM 本身的最大 warp 容量
#      SM's maximum warp capacity


class OccupancyCalculator:
    """
    Theoretical occupancy based on launch configuration and resource limits.
    基于启动配置和资源限制的理论 SM 占用率。
    
    活跃 warp 数受三个因素限制的最小值：
    The number of active warps is the minimum of three constraints:
      1. MaxWarpsPerSM（硬件限制 | hardware limit）
      2. MaxSharedPerBlock / SharedMemoryPerBlock（共享内存限制 | shared memory limit）
      3. ThreadsPerBlock // WarpSize（线程数限制 | thread count limit）
    """

    @staticmethod
    def Calculate(ThreadsPerBlock, SharedMemoryPerBlock,
                  MaxWarpsPerSM=32, MaxSharedPerBlock=49152,
                  WarpSize=32):
        """
        计算理论 SM 占用率。
        Calculate theoretical SM occupancy.
        
        :param ThreadsPerBlock:      每 Block 线程数（BlockDimX）
        :param SharedMemoryPerBlock: 每 Block 共享内存字节数
        :param MaxWarpsPerSM:        每 SM 最大 Warp 数（模拟器配置，默认 32）
        :param MaxSharedPerBlock:    每 Block 最大共享内存字节（模拟器配置，默认 49152）
        :param WarpSize:             Warp 大小（固定 32）
        :return:                     float 占用率 0.0 ~ 1.0
        """
        # 最多能放的 Block 数（取整）| Max blocks that fit (floor division)
        MaxBlocksPerSM = MaxSharedPerBlock // SharedMemoryPerBlock if SharedMemoryPerBlock > 0 else 32

        # 三种限制下的活跃 warp 数 | Active warps under three constraints
        # 1. SM 容量限制 | SM capacity limit
        FromSM = MaxWarpsPerSM
        # 2. 共享内存限制 | Shared memory limit
        FromShared = MaxBlocksPerSM * (ThreadsPerBlock // WarpSize)
        # 3. 线程数限制 | Thread count limit
        FromThreads = ThreadsPerBlock // WarpSize

        # min() 取最小值 | Take the minimum of the three
        ActiveWarps = min(FromSM, FromShared, FromThreads)

        # 占用率 = 活跃 warp / 最大 warp
        # Occupancy = active warps / max warps
        return ActiveWarps / MaxWarpsPerSM if MaxWarpsPerSM > 0 else 0.0
