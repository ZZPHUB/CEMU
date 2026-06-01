class DeviceReport:
    """
    Comprehensive report covering race conditions, warp divergence,
    shared memory bank conflicts, global memory coalescing, and occupancy.
    """

    def __init__(self):
        # Race condition
        self._RaceDetails = []
        self._HasRace = False

        # Divergence
        self._DivergenceRate = 0.0
        self._TotalBranches = 0
        self._DivergentBranches = 0

        # Bank conflicts
        self._BankConflicts = {}
        self._BankConflictRate = 0.0

        # Coalescing
        self._CoalescingRatio = 1.0
        self._CoalescedCount = 0
        self._TotalGlobalAccesses = 0

        # Occupancy
        self._Occupancy = 1.0

        # General stats
        self._TotalMemoryAccesses = 0
        self._FuzzRoundsUsed = 1
        self._ExecutionTimestamps = 0

    @property
    def HasRace(self):
        """bool: True if any race condition was detected."""
        return self._HasRace

    @HasRace.setter
    def HasRace(self, Value):
        self._HasRace = Value

    @property
    def RaceDetails(self):
        """
        list[RaceRecord]: List of all detected races.
        Empty list if no races.
        """
        return self._RaceDetails

    @RaceDetails.setter
    def RaceDetails(self, Value):
        self._RaceDetails = Value

    @property
    def DivergenceRate(self):
        """float: Ratio of divergent branches to total branches (0.0 ~ 1.0)."""
        return self._DivergenceRate

    @DivergenceRate.setter
    def DivergenceRate(self, Value):
        self._DivergenceRate = Value

    @property
    def TotalBranches(self):
        return self._TotalBranches

    @TotalBranches.setter
    def TotalBranches(self, Value):
        self._TotalBranches = Value

    @property
    def DivergentBranches(self):
        return self._DivergentBranches

    @DivergentBranches.setter
    def DivergentBranches(self, Value):
        self._DivergentBranches = Value

    @property
    def BankConflicts(self):
        """
        dict[int, int]: {BankId: ConflictCount}
        """
        return self._BankConflicts

    @BankConflicts.setter
    def BankConflicts(self, Value):
        self._BankConflicts = Value

    @property
    def BankConflictRate(self):
        return self._BankConflictRate

    @BankConflictRate.setter
    def BankConflictRate(self, Value):
        self._BankConflictRate = Value

    @property
    def CoalescingRatio(self):
        """float: Fraction of warp-level global memory accesses that are fully coalesced (0.0 ~ 1.0)."""
        return self._CoalescingRatio

    @CoalescingRatio.setter
    def CoalescingRatio(self, Value):
        self._CoalescingRatio = Value

    @property
    def CoalescedCount(self):
        return self._CoalescedCount

    @CoalescedCount.setter
    def CoalescedCount(self, Value):
        self._CoalescedCount = Value

    @property
    def TotalGlobalAccesses(self):
        return self._TotalGlobalAccesses

    @TotalGlobalAccesses.setter
    def TotalGlobalAccesses(self, Value):
        self._TotalGlobalAccesses = Value

    @property
    def Occupancy(self):
        """float: Theoretical SM occupancy (0.0 ~ 1.0)."""
        return self._Occupancy

    @Occupancy.setter
    def Occupancy(self, Value):
        self._Occupancy = Value

    @property
    def TotalMemoryAccesses(self):
        """int: Total number of device memory accesses across all threads."""
        return self._TotalMemoryAccesses

    @TotalMemoryAccesses.setter
    def TotalMemoryAccesses(self, Value):
        self._TotalMemoryAccesses = Value

    @property
    def FuzzRoundsUsed(self):
        """int: Number of fuzzing rounds executed (1 if Deterministic mode)."""
        return self._FuzzRoundsUsed

    @FuzzRoundsUsed.setter
    def FuzzRoundsUsed(self, Value):
        self._FuzzRoundsUsed = Value

    @property
    def ExecutionTimestamps(self):
        """int: Total simulated timestamp ticks (each yield = 1 tick)."""
        return self._ExecutionTimestamps

    @ExecutionTimestamps.setter
    def ExecutionTimestamps(self, Value):
        self._ExecutionTimestamps = Value

    def __str__(self):
        Lines = []
        Lines.append("=== DeviceReport ===")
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
        return "\n".join(Lines)


class MultiGPUReport:
    """
    Aggregated report for multi-GPU simulation.

    Contains per-device DeviceReport instances plus
    cross-device transfer statistics.
    """

    def __init__(self):
        self._DeviceReports = {}
        self._TotalMemcpyBytes = 0
        self._MemcpyCount = 0

    def AddDeviceReport(self, DeviceId, Report):
        """Store a single-device report."""
        self._DeviceReports[DeviceId] = Report

    def GetDeviceReport(self, DeviceId):
        """
        Get the DeviceReport for a specific device.

        @param DeviceId: GPU device index
        @return: DeviceReport

        Raises KeyError if no report exists for this device.
        """
        if DeviceId not in self._DeviceReports:
            raise KeyError(f"No report for DeviceId {DeviceId}")
        return self._DeviceReports[DeviceId]

    def GetDeviceIds(self):
        """Return list of device IDs that ran a kernel."""
        return sorted(self._DeviceReports.keys())

    @property
    def DeviceReportCount(self):
        """int: Number of device reports collected."""
        return len(self._DeviceReports)

    @property
    def TotalMemcpyBytes(self):
        """int: Total bytes transferred via Memcpy operations."""
        return self._TotalMemcpyBytes

    @TotalMemcpyBytes.setter
    def TotalMemcpyBytes(self, Value):
        self._TotalMemcpyBytes = Value

    @property
    def MemcpyCount(self):
        """int: Number of Memcpy operations performed."""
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
        for Did in sorted(self._DeviceReports.keys()):
            Lines.append(f"\n--- Device {Did} Report ---")
            Lines.append(str(self._DeviceReports[Did]))
        return "\n".join(Lines)
