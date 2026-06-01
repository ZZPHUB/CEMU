class OccupancyCalculator:
    """
    Theoretical occupancy based on launch configuration and resource limits.
    """

    @staticmethod
    def Calculate(ThreadsPerBlock, SharedMemoryPerBlock,
                  MaxWarpsPerSM=32, MaxSharedPerBlock=49152,
                  WarpSize=32):
        """
        @param ThreadsPerBlock:      BlockDimX
        @param SharedMemoryPerBlock: Total shared memory per block (bytes)
        @param MaxWarpsPerSM:        From simulator config
        @param MaxSharedPerBlock:    From simulator config
        @param WarpSize:             Always 32
        @return:                     float occupancy (0.0 ~ 1.0)
        """
        MaxWarpsPerBlock = ThreadsPerBlock // WarpSize
        if MaxWarpsPerBlock == 0:
            MaxWarpsPerBlock = 1

        # Limit by shared memory
        if SharedMemoryPerBlock > 0:
            MaxByShared = MaxSharedPerBlock // SharedMemoryPerBlock
        else:
            MaxByShared = MaxWarpsPerSM

        # Limit by threads
        MaxByThreads = MaxWarpsPerSM

        ActiveWarps = min(MaxWarpsPerBlock, MaxByShared, MaxByThreads)
        Occupancy = ActiveWarps / MaxWarpsPerSM

        return Occupancy
