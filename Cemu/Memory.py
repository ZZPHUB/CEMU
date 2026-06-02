from Cemu.Analysis.BankAnalyzer import BankAnalyzer as _BankAnalyzer
from collections import defaultdict as _defaultdict


class AccessRecord:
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

    def __init__(self, BlockId, WarpId):
        self.BlockId = BlockId
        self.WarpId = WarpId

    def __repr__(self):
        return f"SyncRecord(Block{self.BlockId} Warp{self.WarpId})"


class BranchRecord:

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

    _NextId = 0

    def __init__(self, Size, DType='float32', DeviceId=0):
        self._Size = Size
        self._DType = DType
        self._DeviceId = DeviceId
        self._BufferId = DeviceBuffer._NextId
        DeviceBuffer._NextId += 1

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

        self._IsMutated = False

    def GetItem(self, Index):
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for buffer of size {self._Size}")
        return self._Data[Index]

    def SetItem(self, Index, Value):
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for buffer of size {self._Size}")
        self._Data[Index] = Value
        self._IsMutated = True

    def GetLength(self):
        return self._Size

    def GetDType(self):
        return self._DType

    def Fill(self, Values):
        ValList = list(Values)
        if len(ValList) != self._Size:
            raise ValueError(
                f"Values length {len(ValList)} does not match buffer size {self._Size}"
            )
        self._Data = ValList
        self._IsMutated = True

    def __getitem__(self, Key):
        return self.GetItem(Key)

    def __setitem__(self, Key, Value):
        self.SetItem(Key, Value)

    def GetSnapshot(self):
        return list(self._Data)

    def _CemuRead(self, Index, Ctx):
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


class SharedArray:

    def __init__(self, Size, DType, BlockId, BankAnalyzer, ElementSize=4,
                 DeviceId=0):
        self._Size = Size
        self._DType = DType
        self._BlockId = BlockId
        self._BankAnalyzer = BankAnalyzer
        self._ElementSize = ElementSize
        self._DeviceId = DeviceId
        self._BufferId = -1
        self._Data = [0.0 if DType == 'float32' else 0] * Size

    def GetItem(self, Index):
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for SharedArray of size {self._Size}")
        return self._Data[Index]

    def SetItem(self, Index, Value):
        if Index < 0 or Index >= self._Size:
            raise IndexError(f"Index {Index} out of bounds for SharedArray of size {self._Size}")
        self._Data[Index] = Value

    def GetLength(self):
        return self._Size

    def _CemuRead(self, Index, Ctx):
        BankId = (Index * self._ElementSize) % 32
        self._BankAnalyzer.RecordAccess(Ctx._BlockIdxX, Ctx._WarpId, Ctx._LaneId, BankId)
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
        BankId = (Index * self._ElementSize) % 32
        self._BankAnalyzer.RecordAccess(Ctx._BlockIdxX, Ctx._WarpId, Ctx._LaneId, BankId)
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


class SharedMemoryManager:

    def __init__(self, MaxSharedMemoryPerBlock, DeviceId=0):
        self._MaxSharedMemoryPerBlock = MaxSharedMemoryPerBlock
        self._DeviceId = DeviceId
        self._BankAnalyzer = _BankAnalyzer()
        self._BlockArrays = _defaultdict(dict)
        self._BlockBytes = {}

    def GetOrCreateSharedArray(self, BlockId, Size, DType):
        ElementSize = _DTypeSize(DType)
        TotalBytes = Size * ElementSize

        Cache = self._BlockArrays[BlockId]
        CacheKey = (Size, DType)
        if CacheKey in Cache:
            return Cache[CacheKey]

        CurrentTotal = self._BlockBytes.get(BlockId, 0)
        if CurrentTotal + TotalBytes > self._MaxSharedMemoryPerBlock:
            raise RuntimeError(
                f"Shared memory limit exceeded: {CurrentTotal + TotalBytes} > "
                f"{self._MaxSharedMemoryPerBlock}"
            )

        SA = SharedArray(
            Size=Size, DType=DType,
            BlockId=BlockId,
            BankAnalyzer=self._BankAnalyzer,
            ElementSize=ElementSize,
            DeviceId=self._DeviceId,
        )
        Cache[CacheKey] = SA
        self._BlockBytes[BlockId] = CurrentTotal + TotalBytes
        return SA

    def GetUsedBytes(self, BlockId):
        return self._BlockBytes.get(BlockId, 0)

    def GetBankAnalyzer(self):
        return self._BankAnalyzer

    def Reset(self):
        self._BlockArrays.clear()
        self._BlockBytes.clear()
        self._BankAnalyzer.Reset()


def _DTypeSize(DType):
    if DType in ('float64', 'int64'):
        return 8
    return 4
