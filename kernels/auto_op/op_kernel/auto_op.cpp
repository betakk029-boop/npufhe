#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t AUTO_OP_V2_5_BUFFER_NUM = 2;
constexpr uint32_t AUTO_OP_V2_5_BYTES_PER_REPEAT = 256;
constexpr uint32_t AUTO_OP_MAX_RNS = 256;
constexpr uint32_t AUTO_OP_V2_5_BLOCK_ALIGN_ELEMS = 32 / sizeof(int32_t);

template <AscendC::HardEvent event>
__aicore__ inline void SyncHardEvent()
{
    AscendC::TEventID eventId = GetTPipePtr()->FetchEventID(event);
    AscendC::SetFlag<event>(eventId);
    AscendC::WaitFlag<event>(eventId);
    GetTPipePtr()->ReleaseEventID<event>(eventId);
}

class KernelAutoOpV25Reverse {
public:
    __aicore__ inline KernelAutoOpV25Reverse() {}

    __aicore__ inline void Init(GM_ADDR x,
                                GM_ADDR byteOffsets,
                                GM_ADDR signMask,
                                GM_ADDR dst,
                                const AutoOpTilingData* tiling,
                                TPipe* pipeIn)
    {
        (void)byteOffsets;
        (void)signMask;
        pipe = pipeIn;
        xBase = (__gm__ int32_t*)x;
        dstBase = (__gm__ int32_t*)dst;

        numRns = tiling->numRns;
        polyDegree = tiling->polyDegree;
        headCoreNum = tiling->headCoreNum;
        headCoreRows = tiling->headCoreRows;
        tailCoreNum = tiling->tailCoreNum;
        tailCoreRows = tiling->tailCoreRows;
        bodyLength = tiling->bodyLength;
        prefixBodyLength = tiling->prefixBodyLength;
        tileNum = tiling->tileNum;
        tileLength = tiling->tileLength;
        lastTileLength = tiling->lastTileLength;
        hasHeadElement = tiling->hasHeadElement;

        coreId = GetBlockIdx();
        rowCount = 0;
        rowStart = 0;

        if (coreId < headCoreNum) {
            rowCount = headCoreRows;
            rowStart = coreId * headCoreRows;
        } else if (coreId < headCoreNum + tailCoreNum) {
            rowCount = tailCoreRows;
            rowStart = headCoreNum * headCoreRows + (coreId - headCoreNum) * tailCoreRows;
        }

        if (rowStart + rowCount > numRns) {
            rowCount = rowStart < numRns ? (numRns - rowStart) : 0;
        }

        const uint32_t maxTileLength = MaxTileLength();
        tileCapacity = AlignUp(maxTileLength, ElementsPerRepeat());
        srcTileCapacity = AlignUp(maxTileLength + AUTO_OP_V2_5_BLOCK_ALIGN_ELEMS - 1U, ElementsPerRepeat());
        for (uint32_t i = 0; i < numRns; ++i) {
            qArrayCache[i] = static_cast<uint32_t>(tiling->qArray[i]);
        }

        if (tileCapacity > 0 && srcTileCapacity > 0) {
            pipe->InitBuffer(srcQueue, AUTO_OP_V2_5_BUFFER_NUM, srcTileCapacity * sizeof(int32_t));
            pipe->InitBuffer(outQueue, AUTO_OP_V2_5_BUFFER_NUM, tileCapacity * sizeof(int32_t));
            pipe->InitBuffer(fullOffsetBuf, tileCapacity * sizeof(uint32_t));
            pipe->InitBuffer(tailOffsetBuf, tileCapacity * sizeof(uint32_t));
            pipe->InitBuffer(tmpBuf, tileCapacity * sizeof(int32_t));
            pipe->InitBuffer(maskBuf, tileCapacity * sizeof(uint32_t));
            InitReverseOffsets(fullOffsetBuf.Get<uint32_t>(), tileLength);
            InitReverseOffsets(tailOffsetBuf.Get<uint32_t>(), lastTileLength);
        }
    }

    __aicore__ inline void Process()
    {
        if (rowCount == 0 || polyDegree == 0) {
            return;
        }

        for (uint32_t row = 0; row < rowCount; ++row) {
            const uint32_t rnsIdx = rowStart + row;
            const uint32_t q = qArrayCache[rnsIdx];

            GlobalTensor<int32_t> srcRow;
            GlobalTensor<int32_t> dstRow;
            srcRow.SetGlobalBuffer(xBase + static_cast<uint64_t>(rnsIdx) * polyDegree, polyDegree);
            dstRow.SetGlobalBuffer(dstBase + static_cast<uint64_t>(rnsIdx) * polyDegree, polyDegree);

            if (hasHeadElement != 0U && prefixBodyLength == 0U) {
                dstRow.SetValue(0, srcRow.GetValue(0));
            }
            if (bodyLength == 0 || tileCapacity == 0) {
                continue;
            }

            uint32_t bodyOffset = 0;
            if (prefixBodyLength != 0U) {
                CopyInPrefix(srcRow, bodyOffset, prefixBodyLength);
                ComputePrefix(srcRow, q, prefixBodyLength);
                CopyOutPrefix(dstRow, prefixBodyLength);
                bodyOffset += prefixBodyLength;
            }

            ProcessMainBody(srcRow, dstRow, q, bodyOffset);
        }
    }

private:
    __aicore__ inline uint32_t MaxTileLength() const
    {
        uint32_t maxTileLength = tileLength > lastTileLength ? tileLength : lastTileLength;
        maxTileLength = prefixBodyLength > maxTileLength ? prefixBodyLength : maxTileLength;
        const uint32_t prefixTotalLength = prefixBodyLength + hasHeadElement;
        return prefixTotalLength > maxTileLength ? prefixTotalLength : maxTileLength;
    }

    __aicore__ inline uint32_t ElementsPerRepeat() const
    {
        return AUTO_OP_V2_5_BYTES_PER_REPEAT / sizeof(int32_t);
    }

    __aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) const
    {
        return align == 0 ? value : ((value + align - 1) / align) * align;
    }

    __aicore__ inline uint32_t AlignDown(uint32_t value, uint32_t align) const
    {
        return align == 0 ? value : (value / align) * align;
    }

    __aicore__ inline int32_t NegateModQScalar(int32_t value, uint32_t q) const
    {
        return value == 0 ? 0 : static_cast<int32_t>(q - static_cast<uint32_t>(value));
    }

    __aicore__ inline void InitReverseOffsets(LocalTensor<uint32_t> offsets, uint32_t length)
    {
        if (length == 0) {
            return;
        }
        for (uint32_t i = 0; i < length; ++i) {
            offsets.SetValue(i, static_cast<uint32_t>((length - 1 - i) * sizeof(int32_t)));
        }
        for (uint32_t i = length; i < tileCapacity; ++i) {
            offsets.SetValue(i, 0U);
        }
    }

    __aicore__ inline uint32_t MainTileCount() const
    {
        return tileNum + (lastTileLength != 0U ? 1U : 0U);
    }

    __aicore__ inline uint32_t MainTileLength(uint32_t tileIdx) const
    {
        return tileIdx < tileNum ? tileLength : lastTileLength;
    }

    __aicore__ inline bool IsTailTile(uint32_t tileIdx) const
    {
        return tileIdx >= tileNum;
    }

    __aicore__ inline void ProcessMainBody(const GlobalTensor<int32_t>& srcRow,
                                           const GlobalTensor<int32_t>& dstRow,
                                           uint32_t q,
                                           uint32_t bodyOffsetBase)
    {
        const uint32_t mainTileCount = MainTileCount();
        if (mainTileCount == 0) {
            return;
        }

        uint32_t currentOffset = bodyOffsetBase;
        uint32_t currentLength = MainTileLength(0);
        bool currentIsTail = IsTailTile(0);
        uint32_t pendingOutOffset = 0;
        uint32_t pendingOutLength = 0;
        bool hasPendingOut = false;
        CopyInMain(srcRow, currentOffset, currentLength);

        for (uint32_t tileIdx = 0; tileIdx < mainTileCount; ++tileIdx) {
            SyncHardEvent<AscendC::HardEvent::MTE2_V>();

            if (hasPendingOut) {
                CopyOut(dstRow, pendingOutOffset, pendingOutLength);
                hasPendingOut = false;
            }

            if (tileIdx + 1U < mainTileCount) {
                const uint32_t nextOffset = bodyOffsetBase + (tileIdx + 1U) * tileLength;
                const uint32_t nextLength = MainTileLength(tileIdx + 1U);
                const bool nextIsTail = IsTailTile(tileIdx + 1U);
                CopyInMain(srcRow, nextOffset, nextLength);
                Compute(q, currentOffset, currentLength, currentIsTail);
                pendingOutOffset = currentOffset;
                pendingOutLength = currentLength;
                hasPendingOut = true;
                currentOffset = nextOffset;
                currentLength = nextLength;
                currentIsTail = nextIsTail;
                continue;
            }

            Compute(q, currentOffset, currentLength, currentIsTail);
            pendingOutOffset = currentOffset;
            pendingOutLength = currentLength;
            hasPendingOut = true;
        }

        if (hasPendingOut) {
            CopyOut(dstRow, pendingOutOffset, pendingOutLength);
        }
    }

    __aicore__ inline void CopyInPrefix(const GlobalTensor<int32_t>& srcRow, uint32_t bodyOffset, uint32_t length)
    {
        LocalTensor<int32_t> srcLocal = srcQueue.AllocTensor<int32_t>();
        const uint32_t srcBase = polyDegree - bodyOffset - length;
        const DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(int32_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(srcLocal, srcRow[srcBase], copyParams, padParams);
        srcQueue.EnQue(srcLocal);
    }

    __aicore__ inline void CopyInMain(const GlobalTensor<int32_t>& srcRow, uint32_t bodyOffset, uint32_t length)
    {
        LocalTensor<int32_t> srcLocal = srcQueue.AllocTensor<int32_t>();
        const uint32_t srcBase = polyDegree - bodyOffset - length;
        const uint32_t alignedSrcBase = AlignDown(srcBase, AUTO_OP_V2_5_BLOCK_ALIGN_ELEMS);
        const uint32_t srcSkewElems = srcBase - alignedSrcBase;
        const uint32_t alignedLength = length + srcSkewElems;
        const DataCopyExtParams copyParams{1, static_cast<uint32_t>(alignedLength * sizeof(int32_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(srcLocal, srcRow[alignedSrcBase], copyParams, padParams);
        srcQueue.EnQue(srcLocal);
    }

    __aicore__ inline void Compute(uint32_t q, uint32_t bodyOffset, uint32_t length, bool isTail)
    {
        LocalTensor<int32_t> srcLocal = srcQueue.DeQue<int32_t>();
        LocalTensor<int32_t> outLocal = outQueue.AllocTensor<int32_t>();
        LocalTensor<uint32_t> offsets =
            isTail ? tailOffsetBuf.Get<uint32_t>() : fullOffsetBuf.Get<uint32_t>();
        const uint32_t srcBase = polyDegree - bodyOffset - length;
        const uint32_t alignedSrcBase = AlignDown(srcBase, AUTO_OP_V2_5_BLOCK_ALIGN_ELEMS);
        const uint32_t srcSkewElems = srcBase - alignedSrcBase;
        const uint32_t srcBaseAddr = static_cast<uint32_t>(srcSkewElems * sizeof(int32_t));

        srcLocal.SetSize(length + srcSkewElems);
        outLocal.SetSize(length);
        Gather(outLocal, srcLocal, offsets, srcBaseAddr, length);
        NegateModQVec(outLocal, q, length);

        srcQueue.FreeTensor(srcLocal);
        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void ComputePrefix(const GlobalTensor<int32_t>& srcRow, uint32_t q, uint32_t length)
    {
        LocalTensor<int32_t> srcLocal = srcQueue.DeQue<int32_t>();
        LocalTensor<int32_t> outLocal = outQueue.AllocTensor<int32_t>();

        outLocal.SetSize(hasHeadElement + length);
        outLocal.SetValue(0, srcRow.GetValue(0));
        for (uint32_t i = 0; i < length; ++i) {
            outLocal.SetValue(hasHeadElement + i, NegateModQScalar(srcLocal.GetValue(length - 1U - i), q));
        }

        srcQueue.FreeTensor(srcLocal);
        outQueue.EnQue(outLocal);
    }

    __aicore__ inline void CopyOutPrefix(const GlobalTensor<int32_t>& dstRow, uint32_t length)
    {
        LocalTensor<int32_t> outLocal = outQueue.DeQue<int32_t>();
        const uint32_t totalLength = hasHeadElement + length;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(totalLength * sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(dstRow[0], outLocal[0], copyParams);
        outQueue.FreeTensor(outLocal);
    }

    __aicore__ inline void CopyOut(const GlobalTensor<int32_t>& dstRow, uint32_t bodyOffset, uint32_t length)
    {
        LocalTensor<int32_t> outLocal = outQueue.DeQue<int32_t>();
        const uint32_t dstOffset = hasHeadElement + bodyOffset;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(int32_t)), 0, 0, 0};
        SyncHardEvent<AscendC::HardEvent::V_MTE3>();
        DataCopyPad(dstRow[dstOffset], outLocal[0], copyParams);
        outQueue.FreeTensor(outLocal);
    }

    __aicore__ inline void NegateModQVec(LocalTensor<int32_t> values, uint32_t q, uint32_t length)
    {
        LocalTensor<int32_t> tmpLocal = tmpBuf.Get<int32_t>();
        LocalTensor<uint32_t> zeroMask = maskBuf.Get<uint32_t>();

        Adds(tmpLocal, values, static_cast<int32_t>(0), length);
        Muls(values, values, static_cast<int32_t>(-1), length);
        Adds(values, values, static_cast<int32_t>(q), length);

        Adds(tmpLocal, tmpLocal, static_cast<int32_t>(-1), length);
        ShiftRight(zeroMask, tmpLocal.template ReinterpretCast<uint32_t>(), static_cast<uint32_t>(31), length);
        Muls(tmpLocal, zeroMask.template ReinterpretCast<int32_t>(), static_cast<int32_t>(q), length);
        Sub(values, values, tmpLocal, length);
    }

private:
    TPipe* pipe = nullptr;

    __gm__ int32_t* xBase = nullptr;
    __gm__ int32_t* dstBase = nullptr;

    uint32_t numRns = 0;
    uint32_t polyDegree = 0;
    uint32_t headCoreNum = 0;
    uint32_t headCoreRows = 0;
    uint32_t tailCoreNum = 0;
    uint32_t tailCoreRows = 0;
    uint32_t bodyLength = 0;
    uint32_t prefixBodyLength = 0;
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t lastTileLength = 0;
    uint32_t hasHeadElement = 0;
    uint32_t tileCapacity = 0;
    uint32_t srcTileCapacity = 0;
    uint32_t coreId = 0;
    uint32_t rowStart = 0;
    uint32_t rowCount = 0;
    uint32_t qArrayCache[AUTO_OP_MAX_RNS] = {};

    TQue<QuePosition::VECIN, AUTO_OP_V2_5_BUFFER_NUM> srcQueue;
    TQue<QuePosition::VECOUT, AUTO_OP_V2_5_BUFFER_NUM> outQueue;
    TBuf<QuePosition::VECCALC> fullOffsetBuf;
    TBuf<QuePosition::VECCALC> tailOffsetBuf;
    TBuf<QuePosition::VECCALC> tmpBuf;
    TBuf<QuePosition::VECCALC> maskBuf;
};
}  // namespace

extern "C" __global__ __aicore__ void auto_op(GM_ADDR x,
                                              GM_ADDR byte_offsets_32,
                                              GM_ADDR sign_mask,
                                              GM_ADDR dst,
                                              GM_ADDR workspace,
                                              GM_ADDR tiling)
{
    (void)workspace;
    if (!TILING_KEY_IS(1)) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(AutoOpTilingData, tilingData, tiling);
    TPipe pipe;
    KernelAutoOpV25Reverse op;
    op.Init(x, byte_offsets_32, sign_mask, dst, &tilingData, &pipe);
    op.Process();
}
