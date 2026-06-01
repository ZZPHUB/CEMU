from Cemu.Analysis.BankAnalyzer import BankAnalyzer


class AccessRecord:
    """
    Record of a single memory access.

    Fields:
      Timestamp:   int — global tick counter
      DeviceId:    int — GPU device ID
      BlockId:     int
      WarpId:      int  (within block)
      LaneId:      int  (0-31, within warp)
      MemoryType:  str  — "global" or "shared"
      BufferId:    int  — identifies which DeviceBuffer or SharedArray
      Address:     int  — element index
      IsWrite:     bool — True if write, False if read
      WriteValue:  any  — value written (None for reads)
      Epoch:       int  — epoch counter within the block
    """

    def __init__(self, BlockId, WarpId, LaneId, MemoryType, BufferId,
                 Address, IsWrite, WriteValue=None, Epoch=0, Timestamp=0,
                 DeviceId=0):
        self.Timestamp = Timestamp
        self.DeviceId = DeviceId
        self.BlockId = BlockId
        self.WarpId = WarpId
        self.LaneId = LaneId
        self.MemoryType = MemoryType
        self.BufferId = BufferId
        self.Address = Address
        self.IsWrite = IsWrite
        self.WriteValue = WriteValue
        self.Epoch = Epoch

    def __repr__(self):
        RW = "W" if self.IsWrite else "R"
        return (f"AccessRecord(D{self.DeviceId}B{self.BlockId}W{self.WarpId}"
                f"L{self.LaneId} {RW} addr={self.Address} type={self.MemoryType} "
                f"epoch={self.Epoch} ts={self.Timestamp})")


class SyncRecord:
    """
    Yielded when a warp reaches __syncthreads.

    Fields:
      BlockId:  int
      WarpId:   int
    """

    def __init__(self, BlockId, WarpId):
        self.BlockId = BlockId
        self.WarpId = WarpId

    def __repr__(self):
        return f"SyncRecord(Block{self.BlockId} Warp{self.WarpId})"


class BranchRecord:
    """
    Yielded when a thread enters a branch path (if/else).

    Fields:
      BlockId:    int
      WarpId:     int
      LaneId:     int  (0-31)
      BranchSite: int  — unique ID for this branch point
      Path:       str  — 'if' or 'else'
      Timestamp:  int
    """

    def __init__(self, BlockId, WarpId, LaneId, BranchSite, Path, Timestamp=0):
        self.Timestamp = Timestamp
        self.BlockId = BlockId
        self.WarpId = WarpId
        self.LaneId = LaneId
        self.BranchSite = BranchSite
        self.Path = Path

    def __repr__(self):
        return (f"BranchRecord(B{self.BlockId}W{self.WarpId}L{self.LaneId} "
                f"site={self.BranchSite} path={self.Path})")


class DeviceBuffer:
    """
    Simulated device-side global memory buffer.

    Records all read/write accesses for later trace analysis.
    """

    # Class-level counter for buffer ID
    _NextId = 0

    def __init__(self, Size, DType='float32', DeviceId=0):
        """
        @param Size:     Number of elements
        @param DType:    Data type string ('float32', 'int32', 'float64', 'int64')
        @param DeviceId: GPU device ID that owns this buffer
        """
        self._Size = Size
        self._DType = DType
        self._DeviceId = DeviceId
        self._BufferId = DeviceBuffer._NextId
        DeviceBuffer._NextId += 1

        # Initialize data storage
        import struct
        if DType == 'float32':
            self._Data = [0.0] * Size
            self._ElementSize = 4
            self._PackFmt = 'f'
        elif DType == 'int32':
            self._Data = [0] * Size
            self._ElementSize = 4
            self._PackFmt = 'i'
        elif DType == 'float64':
            self._Data = [0.0] * Size
            self._ElementSize = 8
            self._PackFmt = 'd'
        elif DType == 'int64':
            self._Data = [0] * Size
            self._ElementSize = 8
            self._PackFmt = 'q'
        else:
            raise ValueError(f"Unsupported DType: {DType}")

        # Track whether this buffer was written to (for fuzzing snapshots)
        self._IsMutated = False

    def GetItem(self, Index):
        """
        Read value at Index. Host-side access only (direct, no scheduling yield).

        @param Index:  Integer index (0-based)
        @return:       Value at Index
        """
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for buffer of size {self._Size}")
        return self._Data[Index]

    def SetItem(self, Index, Value):
        """
        Write Value at Index. Host-side access only.

        @param Index:  Integer index (0-based)
        @param Value:  Value to write
        """
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for buffer of size {self._Size}")
        self._Data[Index] = Value
        self._IsMutated = True

    def GetLength(self):
        """Return number of elements in the buffer."""
        return self._Size

    def GetDType(self):
        """Return dtype string ('float32', 'int32', etc.)."""
        return self._DType

    def Fill(self, Values):
        """
        Bulk-fill buffer from a list or array.

        @param Values:  Iterable of values. Must match buffer length.
        """
        ValList = list(Values)
        if len(ValList) != self._Size:
            raise ValueError(f"Values length {len(ValList)} does not match buffer size {self._Size}")
        self._Data = ValList
        self._IsMutated = True

    def __getitem__(self, Key):
        """Delegate to GetItem() — allows buf[0] syntax in host code."""
        return self.GetItem(Key)

    def __setitem__(self, Key, Value):
        """Delegate to SetItem() — allows buf[0] = x syntax in host code."""
        self.SetItem(Key, Value)

    def GetSnapshot(self):
        """Return a copy of the internal data for fuzzing comparison."""
        return list(self._Data)

    def _CemuRead(self, Index, Ctx):
        """
        [Internal] Generator-based read hook.
        Records access to trace, yields to scheduler, resumes and returns value.

        @yield:  AccessRecord
        @return: Value at Index
        """
        Value = self._Data[Index]
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='global',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=False,
            WriteValue=None,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record
        return Value

    def _CemuWrite(self, Index, Value, Ctx):
        self._Data[Index] = Value
        self._IsMutated = True
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='global',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=True,
            WriteValue=Value,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record
        return Value

    def _CemuWrite(self, Index, Value, Ctx):
        """
        [Internal] Generator-based write hook.
        Records access to trace, yields to scheduler, resumes.

        @yield:  AccessRecord
        """
        self._Data[Index] = Value
        self._IsMutated = True
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='global',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=True,
            WriteValue=Value,
            Epoch=Ctx._Epoch,
        )
        yield Record


class SharedArray:
    """
    Per-block shared memory with bank conflict detection.
    """

    def __init__(self, Size, DType, BlockId, BankAnalyzer, ElementSize=4,
                 DeviceId=0):
        """
        @param Size:     Number of elements
        @param DType:    Element dtype
        @param BlockId:  Owning block ID
        @param BankAnalyzer: Shared BankAnalyzer instance
        @param ElementSize: Element size in bytes
        @param DeviceId: GPU device ID that owns this shared memory
        """
        self._Size = Size
        self._DType = DType
        self._BlockId = BlockId
        self._BankAnalyzer = BankAnalyzer
        self._ElementSize = ElementSize
        self._DeviceId = DeviceId
        self._BufferId = -1  # Shared arrays don't need unique buffer IDs
        self._Data = [0.0 if DType == 'float32' else 0] * Size

    def GetItem(self, Index):
        """Read value (host-side, no yield)."""
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for shared array of size {self._Size}")
        return self._Data[Index]

    def SetItem(self, Index, Value):
        """Write value (host-side, no yield)."""
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for shared array of size {self._Size}")
        self._Data[Index] = Value

    def GetLength(self):
        """Return number of elements."""
        return self._Size

    def _CemuRead(self, Index, Ctx):
        """
        [Internal] Generator-based read with bank conflict detection.
        @yield: AccessRecord
        """
        self._BankAnalyzer.RecordAccess(Ctx._BlockIdxX, Ctx._WarpId, Ctx._LaneId, Index)
        Value = self._Data[Index]
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='shared',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=False,
            WriteValue=None,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record
        return Value

    def _CemuWrite(self, Index, Value, Ctx):
        """
        [Internal] Generator-based write with bank conflict detection.
        @yield: AccessRecord
        """
        self._BankAnalyzer.RecordAccess(Ctx._BlockIdxX, Ctx._WarpId, Ctx._LaneId, Index)
        self._Data[Index] = Value
        Record = AccessRecord(
            BlockId=Ctx._BlockIdxX,
            WarpId=Ctx._WarpId,
            LaneId=Ctx._LaneId,
            MemoryType='shared',
            BufferId=self._BufferId,
            Address=Index,
            IsWrite=True,
            WriteValue=Value,
            Epoch=Ctx._Epoch,
            DeviceId=self._DeviceId,
        )
        yield Record
