from collections import defaultdict
from Cemu.Memory import AccessRecord


class RaceRecord:
    """
    A detected race condition.

    Fields:
      Addr:          int
      WarpIds:       list[str]
      AccessType:    str  — "ReadWrite" or "WriteWrite"
      IsCrossBlock:  bool
      Epoch:         int  (None if cross-block)
      ValueSet:      set  (None if not fuzzing)
      Confirmed:     bool
    """

    def __init__(self, Addr, WarpIds, AccessType, IsCrossBlock, Epoch=None, ValueSet=None, Confirmed=False):
        self.Addr = Addr
        self.WarpIds = WarpIds
        self.AccessType = AccessType
        self.IsCrossBlock = IsCrossBlock
        self.Epoch = Epoch
        self.ValueSet = ValueSet
        self.Confirmed = Confirmed

    def __repr__(self):
        return (f"RaceRecord(Addr={self.Addr}, WarpIds={self.WarpIds}, "
                f"Type={self.AccessType}, CrossBlock={self.IsCrossBlock}, "
                f"Epoch={self.Epoch}, Confirmed={self.Confirmed})")


class RaceDetector:
    """
    Multi-strategy race detection.

    Strategy 1 — Trace Analysis:
      For each epoch in each block:
        If 2+ warps access same addr with >=1 write → RaceRecord
      For cross-block accesses (global memory only):
        If 2+ blocks access same addr with >=1 write → RaceRecord (IsCrossBlock=True)

    Strategy 2 — Fuzz Output Comparison:
      Compare per-round snapshots of all DeviceBuffer outputs.
      If same addr has different values across rounds → ConfirmedRace
    """

    @staticmethod
    def FromTrace(AccessTrace, BlockCount, WarpCount):
        """
        Run trace-based detection on the full execution trace.

        @param AccessTrace: list of AccessRecord
        @param BlockCount:  int — number of blocks
        @param WarpCount:   int — number of warps per block
        @return: list[RaceRecord]
        """
        Results = []

        # --- Strategy 1A: Same block, same epoch, cross-warp ---
        # Group accesses by (BlockId, Epoch)
        ByBlockEpoch = defaultdict(list)
        for Rec in AccessTrace:
            if not isinstance(Rec, AccessRecord):
                continue
            ByBlockEpoch[(Rec.BlockId, Rec.Epoch)].append(Rec)

        for (Bid, Epoch), Recs in ByBlockEpoch.items():
            ByAddr = defaultdict(list)
            for R in Recs:
                ByAddr[R.Address].append(R)
            for Addr, Accesses in ByAddr.items():
                HasWrite = any(A.IsWrite for A in Accesses)
                if not HasWrite:
                    continue
                UniqueWarps = set(A.WarpId for A in Accesses)
                UniqueWarpLabels = sorted([f"Block{Bid}.Warp{W}" for W in UniqueWarps])
                if len(UniqueWarps) >= 2:
                    Types = set()
                    if any(not A.IsWrite for A in Accesses):
                        Types.add("ReadWrite")
                    if sum(1 for A in Accesses if A.IsWrite) >= 2:
                        Types.add("WriteWrite")
                    AccessType = "/".join(sorted(Types))
                    Results.append(RaceRecord(
                        Addr=Addr,
                        WarpIds=UniqueWarpLabels,
                        AccessType=AccessType,
                        IsCrossBlock=False,
                        Epoch=Epoch,
                        Confirmed=False
                    ))

        # --- Strategy 1B: Cross-block, same global address ---
        ByAddress = defaultdict(list)
        for Rec in AccessTrace:
            if not isinstance(Rec, AccessRecord) or Rec.MemoryType != 'global':
                continue
            ByAddress[Rec.Address].append(Rec)

        for Addr, Accesses in ByAddress.items():
            HasWrite = any(A.IsWrite for A in Accesses)
            if not HasWrite:
                continue
            UniqueBlocks = set(A.BlockId for A in Accesses)
            if len(UniqueBlocks) < 2:
                continue
            UniqueWarpLabels = sorted(set(
                f"Block{A.BlockId}.Warp{A.WarpId}" for A in Accesses
            ))
            Types = set()
            if any(not A.IsWrite for A in Accesses):
                Types.add("ReadWrite")
            if sum(1 for A in Accesses if A.IsWrite) >= 2:
                Types.add("WriteWrite")
            AccessType = "/".join(sorted(Types))
            # Only add if not already detected as same-block race
            AlreadyExists = any(
                R.Addr == Addr and not R.IsCrossBlock and R.Epoch is not None
                for R in Results
            )
            if not AlreadyExists:
                Results.append(RaceRecord(
                    Addr=Addr,
                    WarpIds=UniqueWarpLabels,
                    AccessType=AccessType,
                    IsCrossBlock=True,
                    Epoch=None,
                    Confirmed=False
                ))

        return Results

    @staticmethod
    def FromFuzzSnapshots(Snapshots, AccessTrace):
        """
        Run fuzz-based detection on per-round snapshots.

        @param Snapshots: list of dict {BufferId: list[values]}
        @param AccessTrace: list of AccessRecord (from the last round, for cross-ref)
        @return: list[RaceRecord] (all with Confirmed=True)
        """
        if not Snapshots or len(Snapshots) < 2:
            return []

        Results = []

        for BufId in Snapshots[0]:
            Length = len(Snapshots[0][BufId])
            for AddrIdx in range(Length):
                ValueSet = set()
                for Snap in Snapshots:
                    ValueSet.add(Snap[BufId][AddrIdx])
                if len(ValueSet) > 1:
                    # Cross-reference with trace to identify warps
                    WarpIds = set()
                    IsCrossBlock = False
                    for Rec in AccessTrace:
                        if (isinstance(Rec, AccessRecord)
                                and Rec.BufferId == BufId
                                and Rec.Address == AddrIdx
                                and Rec.IsWrite):
                            WarpIds.add(f"Block{Rec.BlockId}.Warp{Rec.WarpId}")
                    BlockSet = set()
                    for Rec in AccessTrace:
                        if (isinstance(Rec, AccessRecord)
                                and Rec.BufferId == BufId
                                and Rec.Address == AddrIdx
                                and Rec.IsWrite):
                            BlockSet.add(Rec.BlockId)
                    IsCrossBlock = len(BlockSet) > 1

                    AccessType = "WriteWrite" if len(BlockSet) > 0 else "ReadWrite"

                    Results.append(RaceRecord(
                        Addr=AddrIdx,
                        WarpIds=sorted(WarpIds),
                        AccessType=AccessType,
                        IsCrossBlock=IsCrossBlock,
                        Epoch=None,
                        ValueSet=ValueSet,
                        Confirmed=True
                    ))

        return Results
