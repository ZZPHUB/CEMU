# ============================================================
# CEMU Report Module — Diagnostic Reports
# CEMU 报告模块 — 诊断报告
# ============================================================
# DeviceReport: 单 GPU 设备的完整诊断报告
# DeviceReport: complete diagnostic report for one GPU device
# MultiGPUReport: 多 GPU 场景的聚合报告
# MultiGPUReport: aggregated report for multi-GPU scenarios


class DeviceReport:
    """
    Comprehensive report covering race conditions, warp divergence,
    shared memory bank conflicts, global memory coalescing, and occupancy.
    
    涵盖竞争条件、Warp 分支发散、共享内存 Bank 冲突、
    全局内存合并访问和占用率的完整诊断报告。
    
    由 CUDASimulator.Run() 返回（当 DeviceCount=1 时）
    或包含在 MultiGPUReport 中（当 DeviceCount>1 时）。
    """

    def __init__(self):
        """
        构造函数。所有字段初始化为默认值。
        Constructor. All fields initialized to defaults.
        """
        # --- 数据竞争 | Race condition ---
        self._RaceDetails = []     # 列表：详细竞争记录 | List of RaceRecord objects
        self._HasRace = False      # 布尔：是否存在竞争 | Whether any race exists

        # --- Warp 发散 | Warp divergence ---
        self._DivergenceRate = 0.0      # float：发散率 0.0~1.0 | Divergence rate
        self._TotalBranches = 0         # int：总分支数 | Total branch points encountered
        self._DivergentBranches = 0     # int：发散的分支数 | Divergent branch count

        # --- Bank 冲突 | Shared memory bank conflicts ---
        self._BankConflicts = {}     # dict：{BankId: ConflictCount}
        self._BankConflictRate = 0.0 # float：冲突率 | Conflict rate

        # --- 合并访问 | Global memory coalescing ---
        self._CoalescingRatio = 1.0  # float：合并比例 0.0~1.0 | Coalescing ratio
        self._CoalescedCount = 0     # int：已合并的 warp 访问数 | Coalesced warp accesses
        self._TotalGlobalAccesses = 0 # int：全局内存访问总数 | Total global accesses

        # --- 占用率 | Occupancy ---
        self._Occupancy = 1.0        # float：理论 SM 占用率 | Theoretical SM occupancy

        # --- 通用统计 | General stats ---
        self._TotalMemoryAccesses = 0  # int：总内存访问数 | Total memory accesses
        self._FuzzRoundsUsed = 1       # int：Fuzzing 轮数（1 = 确定性）| Fuzzing rounds
        self._ExecutionTimestamps = 0  # int：模拟时间戳数 | Simulated timestamp count
        self._DeviceId = 0             # int：产生此报告的 GPU 设备 ID

    # @property 使方法可以像属性一样访问（不加括号）
    # @property makes method accessible like an attribute (no parentheses needed)
    @property
    def HasRace(self):
        """bool: 是否检测到数据竞争 | Whether any race condition was detected"""
        return self._HasRace

    @HasRace.setter
    def HasRace(self, Value):
        """setter: 允许 report.HasRace = True 这样的赋值"""
        self._HasRace = Value

    @property
    def RaceDetails(self):
        """
        list[RaceRecord]: 所有检测到的竞争列表。
        字段说明：
          - Addr:         内存地址（元素索引）
          - WarpIds:      竞争的 Warp 列表，如 ["Block0.Warp1", "Block2.Warp0"]
          - AccessType:   "ReadWrite" 或 "WriteWrite"
          - IsCrossBlock: 是否跨 Block
          - Confirmed:    Fuzzing 是否确认
        无竞争时返回空列表 []。
        """
        return self._RaceDetails

    @RaceDetails.setter
    def RaceDetails(self, Value):
        self._RaceDetails = Value

    @property
    def DivergenceRate(self):
        """
        float: 发散分支占总分支的比例 (0.0 ~ 1.0)。
        
        同一 Warp 中，如果部分线程走 if 部分、部分走 else 部分，
        则该分支计为"发散"。每个 if/else 视为一个分支点。
        computed: divergent_branches / total_branches
        """
        return self._DivergenceRate

    @DivergenceRate.setter
    def DivergenceRate(self, Value):
        self._DivergenceRate = Value

    @property
    def TotalBranches(self):
        """int: 总分支数 | Total number of branch points"""
        return self._TotalBranches

    @TotalBranches.setter
    def TotalBranches(self, Value):
        self._TotalBranches = Value

    @property
    def DivergentBranches(self):
        """int: 发散的分支数 | Number of divergent branches"""
        return self._DivergentBranches

    @DivergentBranches.setter
    def DivergentBranches(self, Value):
        self._DivergentBranches = Value

    @property
    def BankConflicts(self):
        """
        dict[int, int]: {BankId: ConflictCount}
        
        BankId 范围 0-31（共享内存有 32 个 Bank）。
        ConflictCount：在单次 warp 指令中，2+ 线程命中同一 Bank 的次数。
        """
        return self._BankConflicts

    @BankConflicts.setter
    def BankConflicts(self, Value):
        self._BankConflicts = Value

    @property
    def BankConflictRate(self):
        """float: Bank 冲突率 | Bank conflict rate"""
        return self._BankConflictRate

    @BankConflictRate.setter
    def BankConflictRate(self, Value):
        self._BankConflictRate = Value

    @property
    def CoalescingRatio(self):
        """
        float: 完全合并的 warp 级全局内存访问比例 (0.0 ~ 1.0)。
        
        完全合并 = 所有 32 个线程访问一个连续的 128 字节对齐内存段。
        coalesced = 128字节对齐的连续段 | 128-byte aligned contiguous segment
        """
        return self._CoalescingRatio

    @CoalescingRatio.setter
    def CoalescingRatio(self, Value):
        self._CoalescingRatio = Value

    @property
    def CoalescedCount(self):
        """int: 合并的 warp 访问数 | Coalesced warp accesses count"""
        return self._CoalescedCount

    @CoalescedCount.setter
    def CoalescedCount(self, Value):
        self._CoalescedCount = Value

    @property
    def TotalGlobalAccesses(self):
        """int: 全局内存 warp 访问总数 | Total global warp accesses"""
        return self._TotalGlobalAccesses

    @TotalGlobalAccesses.setter
    def TotalGlobalAccesses(self, Value):
        self._TotalGlobalAccesses = Value

    @property
    def Occupancy(self):
        """
        float: 理论 SM 占用率 (0.0 ~ 1.0)。
        
        基于每 Block 资源计算：
          active_warps = min(MaxWarpsPerSM,
                             MaxSharedMemory / SharedMemoryPerBlock,
                             ThreadsPerBlock // WarpSize)
          occupancy = active_warps / MaxWarpsPerSM
        """
        return self._Occupancy

    @Occupancy.setter
    def Occupancy(self, Value):
        self._Occupancy = Value

    @property
    def TotalMemoryAccesses(self):
        """int: 所有 warp 的总内存访问数 | Total device memory accesses"""
        return self._TotalMemoryAccesses

    @TotalMemoryAccesses.setter
    def TotalMemoryAccesses(self, Value):
        self._TotalMemoryAccesses = Value

    @property
    def FuzzRoundsUsed(self):
        """int: Fuzzing 轮数（Deterministic 模式为 1）| Fuzzing rounds executed"""
        return self._FuzzRoundsUsed

    @FuzzRoundsUsed.setter
    def FuzzRoundsUsed(self, Value):
        self._FuzzRoundsUsed = Value

    @property
    def ExecutionTimestamps(self):
        """int: 模拟时间戳总数（每个 yield = 1 滴答）| Total simulated ticks"""
        return self._ExecutionTimestamps

    @ExecutionTimestamps.setter
    def ExecutionTimestamps(self, Value):
        self._ExecutionTimestamps = Value

    @property
    def DeviceId(self):
        """
        int: 产生此报告的 GPU 设备 ID | GPU device ID that produced this report.
        """
        return self._DeviceId

    @DeviceId.setter
    def DeviceId(self, Value):
        self._DeviceId = Value

    # __str__ 定义 print(report) 时的输出格式
    # __str__ defines the output format when print(report) is called
    def __str__(self):
        Lines = []
        Lines.append(f"=== DeviceReport (Device {self._DeviceId}) ===")
        Lines.append(f"HasRace:         {self._HasRace}")
        if self._HasRace:
            for R in self._RaceDetails:
                Lines.append(f"  {R}")
        Lines.append(f"DivergenceRate:  {self._DivergenceRate:.4f}")
        Lines.append(f"BankConflicts:   {self._BankConflicts}")
        Lines.append(f"CoalescingRatio: {self._CoalescingRatio:.4f}")
        Lines.append(f"Occupancy:       {self._Occupancy:.4f}")
        Lines.append(f"TotalAccesses:   {self._TotalMemoryAccesses}")
        Lines.append(f"FuzzRounds:      {self._FuzzRoundsUsed}")
        Lines.append(f"Timestamps:      {self._ExecutionTimestamps}")
        # '\n'.join() 用换行符连接列表中的字符串，生成最终输出
        # '\n'.join() joins strings with newlines, producing the final output
        return "\n".join(Lines)


class MultiGPUReport:
    """
    Aggregated report for multi-GPU simulation.
    多 GPU 模拟的聚合报告。
    
    Returned by CUDASimulator.Run() when DeviceCount > 1.
    Contains per-device DeviceReport instances accessible by device ID.
    
    当 DeviceCount > 1 时由 CUDASimulator.Run() 返回。
    包含按设备 ID 访问的每设备 DeviceReport 实例。
    """

    def __init__(self):
        # _DeviceReports 字典：DeviceId → DeviceReport
        # _DeviceReports dict: DeviceId → DeviceReport
        self._DeviceReports = {}
        self._TotalMemcpyBytes = 0  # 跨设备拷贝总字节数 | Total bytes copied via Memcpy
        self._MemcpyCount = 0       # Memcpy 调用次数 | Number of Memcpy calls

    def AddDeviceReport(self, DeviceId, Report):
        """保存单个设备的报告 | Store a single-device report"""
        self._DeviceReports[DeviceId] = Report

    def GetDeviceReport(self, DeviceId):
        """
        获取指定设备的 DeviceReport。
        Get the DeviceReport for a specific device.
        
        :param DeviceId: GPU 设备索引 | GPU device index
        :return: DeviceReport
        :raises KeyError: 如果该设备没有报告 | If no report for this device
        """
        if DeviceId not in self._DeviceReports:
            raise KeyError(f"No report for DeviceId {DeviceId}")
        return self._DeviceReports[DeviceId]

    def GetDeviceIds(self):
        """返回执行了 kernel 的设备 ID 列表 | Return list of device IDs that ran a kernel"""
        # sorted() 返回排序后的列表副本 | sorted() returns a sorted copy
        return sorted(self._DeviceReports.keys())

    @property
    def DeviceReportCount(self):
        """int: 已收集的设备报告数量 | Number of device reports collected"""
        return len(self._DeviceReports)

    @property
    def TotalMemcpyBytes(self):
        """int: 跨设备 Memcpy 传输的总字节数 | Total bytes transferred via Memcpy"""
        return self._TotalMemcpyBytes

    @TotalMemcpyBytes.setter
    def TotalMemcpyBytes(self, Value):
        self._TotalMemcpyBytes = Value

    @property
    def MemcpyCount(self):
        """int: Memcpy 操作次数 | Number of Memcpy operations"""
        return self._MemcpyCount

    @MemcpyCount.setter
    def MemcpyCount(self, Value):
        self._MemcpyCount = Value

    def __str__(self):
        Lines = []
        Lines.append("=== MultiGPUReport ===")
        Lines.append(f"Devices active: {len(self._DeviceReports)}")
        Lines.append(f"Memcpy count:   {self._MemcpyCount}")
        Lines.append(f"Memcpy bytes:   {self._TotalMemcpyBytes}")
        # 按设备 ID 排序输出 | Output sorted by device ID
        for Did in sorted(self._DeviceReports.keys()):
            Lines.append(f"\n--- Device {Did} Report ---")
            Lines.append(str(self._DeviceReports[Did]))
        return "\n".join(Lines)
