#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t IP_BUFFER_NUM = 2;
constexpr uint32_t IP_BYTES_PER_REPEAT = 256;
constexpr uint32_t IP_KERNEL_MAX_RNS = 256;
constexpr uint32_t IP_DEBUG_STAGE_NONE = 0;
constexpr uint32_t IP_DEBUG_STAGE_X_D0 = 1;
constexpr uint32_t IP_DEBUG_STAGE_KEY_D0 = 2;
constexpr uint32_t IP_DEBUG_STAGE_KEY_SHOUP_D0 = 3;
constexpr uint32_t IP_DEBUG_STAGE_TILING_MOD = 4;
constexpr uint32_t IP_DEBUG_STAGE_SHOUP_TERM_D0 = 5;
constexpr uint32_t IP_DEBUG_STAGE_MULLO_D0 = 6;
constexpr uint32_t IP_DEBUG_STAGE_QHAT_D0 = 7;
constexpr uint32_t IP_DEBUG_STAGE_SUB_D0 = 8;
constexpr uint32_t IP_DEBUG_STAGE_NORMALIZE_D0 = 9;
constexpr uint32_t IP_DEBUG_STAGE_ACC_D1 = 10;
constexpr uint32_t IP_DEBUG_STAGE_FULL_ACC = 11;
constexpr uint32_t IP_DEBUG_STAGE = IP_DEBUG_STAGE_NONE;

class KernelIP {
public:
    __aicore__ inline KernelIP() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR key, GM_ADDR key_shoup, GM_ADDR y, const IPTilingData* tiling)
    {
        this->xBase = (__gm__ int32_t*)x;
        this->keyBase = (__gm__ int32_t*)key;
        this->keyShoupBase = (__gm__ int32_t*)key_shoup;
        this->yBase = (__gm__ int32_t*)y;

        this->numRNS = tiling->numRNS;
        this->D = tiling->D;
        this->N = tiling->N;
        this->blockDim = tiling->blockDim;
        this->tileLength = tiling->tileLength;
        this->tileCapacity = ((this->tileLength + ElementsPerRepeat() - 1) / ElementsPerRepeat()) * ElementsPerRepeat();

        for (uint32_t i = 0; i < this->numRNS; ++i) {
            this->qArrayCache[i] = static_cast<uint32_t>(tiling->qArray[i]);
        }

        pipe.InitBuffer(inQueueX, IP_BUFFER_NUM, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(inQueueKey, IP_BUFFER_NUM, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(inQueueKeyShoup, IP_BUFFER_NUM, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufAcc, this->tileCapacity * sizeof(int32_t));

        pipe.InitBuffer(bufA, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufB, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufC, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufD, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufE, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufF, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufG, this->tileCapacity * sizeof(int32_t));
        pipe.InitBuffer(bufH, this->tileCapacity * sizeof(int32_t));

        this->temp1 = bufA.Get<int32_t>();
        this->temp2 = bufB.Get<int32_t>();
        this->temp3 = bufC.Get<int32_t>();
        this->temp4 = bufD.Get<int32_t>();
        this->temp5 = bufE.Get<int32_t>();
        this->temp6 = bufF.Get<int32_t>();
        this->temp7 = bufG.Get<int32_t>();
        this->temp8 = bufH.Get<int32_t>();
        this->vmmTemp1 = this->temp1;
        this->vmmTemp2 = this->temp2;
        this->vmmTemp3 = this->temp3;
        this->vmmTemp4 = this->temp4;
    }

    __aicore__ inline void Process()
    {
        if (this->tileLength == 0 || this->blockDim == 0) {
            return;
        }
        const uint32_t coreId = GetBlockIdx();
        for (uint32_t rnsIdx = coreId; rnsIdx < this->numRNS; rnsIdx += this->blockDim) {
            SetupRnsView(rnsIdx);
            for (uint32_t offset = 0; offset < this->N; offset += this->tileLength) {
                uint32_t length = this->N - offset;
                if (length > this->tileLength) {
                    length = this->tileLength;
                }
                ProcessTile(offset, length, this->qArrayCache[rnsIdx]);
            }
        }
    }

private:
    __aicore__ inline uint32_t ElementsPerRepeat() const
    {
        return IP_BYTES_PER_REPEAT / sizeof(int32_t);
    }

    __aicore__ inline void SetupRnsView(uint32_t rnsIdx)
    {
        const uint64_t rnsBase = static_cast<uint64_t>(rnsIdx) * this->D * this->N;
        this->currentRnsBase = rnsBase;
        xGm.SetGlobalBuffer(this->xBase + rnsBase, this->D * this->N);
        keyGm.SetGlobalBuffer(this->keyBase + rnsBase, this->D * this->N);
        keyShoupGm.SetGlobalBuffer(this->keyShoupBase + rnsBase, this->D * this->N);
        yGm.SetGlobalBuffer(this->yBase + static_cast<uint64_t>(rnsIdx) * this->N, this->N);
    }

private:
    __aicore__ inline void ZeroLocal(LocalTensor<int32_t>& tensor, uint32_t length)
    {
        Duplicate(tensor, static_cast<int32_t>(0), length);
    }

    __aicore__ inline void U32Lo16Local(LocalTensor<int32_t>& out, const LocalTensor<int32_t>& in, uint32_t length)
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftLeft(outU32, inU32, static_cast<uint32_t>(16), length);
        ShiftRight(outU32, outU32, static_cast<uint32_t>(16), length);
    }

    __aicore__ inline void U32Hi16Local(LocalTensor<int32_t>& out, const LocalTensor<int32_t>& in, uint32_t length)
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto outU32 = out.template ReinterpretCast<uint32_t>();
        ShiftRight(outU32, inU32, static_cast<uint32_t>(16), length);
    }

    __aicore__ inline void BitwiseAnd32(LocalTensor<int32_t>& dst,
                                        const LocalTensor<int32_t>& a,
                                        const LocalTensor<int32_t>& b,
                                        uint32_t length)
    {
        auto aU16 = a.template ReinterpretCast<uint16_t>();
        auto bU16 = b.template ReinterpretCast<uint16_t>();
        auto dU16 = dst.template ReinterpretCast<uint16_t>();
        And(dU16, aU16, bU16, length * 2);
    }

    __aicore__ inline void BitwiseOr32(LocalTensor<int32_t>& dst,
                                       const LocalTensor<int32_t>& a,
                                       const LocalTensor<int32_t>& b,
                                       uint32_t length)
    {
        auto aU16 = a.template ReinterpretCast<uint16_t>();
        auto bU16 = b.template ReinterpretCast<uint16_t>();
        auto dU16 = dst.template ReinterpretCast<uint16_t>();
        Or(dU16, aU16, bU16, length * 2);
    }

    __aicore__ inline void BitwiseNot32(LocalTensor<int32_t>& dst, const LocalTensor<int32_t>& a, uint32_t length)
    {
        auto aU16 = a.template ReinterpretCast<uint16_t>();
        auto dU16 = dst.template ReinterpretCast<uint16_t>();
        Not(dU16, aU16, length * 2);
    }

    __aicore__ inline void NormalizeMod(LocalTensor<int32_t>& dst,
                                        const LocalTensor<int32_t>& in,
                                        uint32_t mod,
                                        uint32_t length)
    {
        auto inU32 = in.template ReinterpretCast<uint32_t>();
        auto signU32 = this->vmmTemp1.template ReinterpretCast<uint32_t>();
        ShiftRight(signU32, inU32, static_cast<uint32_t>(31), length);
        Muls(this->vmmTemp2, this->vmmTemp1, static_cast<int32_t>(mod), length);
        Sub(this->vmmTemp3, in, this->vmmTemp2, length);

        Adds(this->vmmTemp4, this->vmmTemp3, -static_cast<int32_t>(mod), length);
        auto tmpU32 = this->vmmTemp4.template ReinterpretCast<uint32_t>();
        ShiftRight(signU32, tmpU32, static_cast<uint32_t>(31), length);
        Muls(this->vmmTemp2, this->vmmTemp1, static_cast<int32_t>(mod), length);
        Add(dst, this->vmmTemp4, this->vmmTemp2, length);
    }

    __aicore__ inline void AddModVec(LocalTensor<int32_t>& dst,
                                     const LocalTensor<int32_t>& a,
                                     const LocalTensor<int32_t>& b,
                                     uint32_t mod,
                                     uint32_t length)
    {
        Add(this->temp7, a, b, length);
        Adds(this->temp8, this->temp7, -static_cast<int32_t>(mod), length);
        auto tmp8U32 = this->temp8.template ReinterpretCast<uint32_t>();
        auto signU32 = this->temp7.template ReinterpretCast<uint32_t>();
        ShiftRight(signU32, tmp8U32, static_cast<uint32_t>(31), length);

        Muls(this->temp7, this->temp7, static_cast<int32_t>(mod), length);
        Add(dst, this->temp8, this->temp7, length);
    }

    __aicore__ inline void MulHiU32LocalVV(LocalTensor<int32_t>& hiOut,
                                           const LocalTensor<int32_t>& aLocal,
                                           const LocalTensor<int32_t>& bLocal,
                                           uint32_t length)
    {
        U32Lo16Local(this->temp3, aLocal, length);
        U32Hi16Local(this->temp4, aLocal, length);
        U32Lo16Local(this->temp5, bLocal, length);
        U32Hi16Local(this->temp6, bLocal, length);

        Mul(this->temp7, this->temp3, this->temp5, length);
        Mul(hiOut, this->temp4, this->temp6, length);
        Mul(this->temp2, this->temp3, this->temp6, length);
        Mul(this->temp6, this->temp4, this->temp5, length);

        U32Lo16Local(this->temp3, this->temp2, length);
        U32Hi16Local(this->temp4, this->temp2, length);
        U32Lo16Local(this->temp5, this->temp6, length);
        U32Hi16Local(this->temp6, this->temp6, length);

        Add(this->temp5, this->temp5, this->temp3, length);
        U32Lo16Local(this->temp3, this->temp5, length);
        {
            auto sumU32 = this->temp5.template ReinterpretCast<uint32_t>();
            ShiftRight(sumU32, sumU32, static_cast<uint32_t>(16), length);
        }
        Add(this->temp4, this->temp4, this->temp6, length);
        Add(this->temp4, this->temp4, this->temp5, length);

        {
            auto tmpU32 = this->temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmpU32, tmpU32, static_cast<uint32_t>(16), length);
        }
        Add(this->temp5, this->temp7, this->temp3, length);

        BitwiseAnd32(this->temp6, this->temp7, this->temp3, length);
        BitwiseOr32(this->temp2, this->temp7, this->temp3, length);
        BitwiseNot32(this->temp5, this->temp5, length);
        BitwiseAnd32(this->temp2, this->temp2, this->temp5, length);
        BitwiseOr32(this->temp6, this->temp6, this->temp2, length);
        {
            auto carryU32 = this->temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carryU32, carryU32, static_cast<uint32_t>(31), length);
        }

        Add(hiOut, hiOut, this->temp4, length);
        Add(hiOut, hiOut, this->temp6, length);
    }

    __aicore__ inline void VectorMulModShoup(LocalTensor<int32_t>& outLocal,
                                             const LocalTensor<int32_t>& xLocal,
                                             const LocalTensor<int32_t>& keyLocal,
                                             const LocalTensor<int32_t>& keyShoupLocal,
                                             uint32_t mod,
                                             uint32_t length)
    {
        Mul(this->temp1, xLocal, keyLocal, length);
        auto shoupU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
        auto twiceU32 = outLocal.template ReinterpretCast<uint32_t>();
        ShiftLeft(twiceU32, shoupU32, static_cast<uint32_t>(1), length);

        MulHiU32LocalVV(this->temp8, xLocal, outLocal, length);
        Muls(this->temp4, this->temp8, static_cast<int32_t>(mod), length);
        Sub(this->temp5, this->temp1, this->temp4, length);
        NormalizeMod(outLocal, this->temp5, mod, length);
    }

    __aicore__ inline void ProcessTile(uint32_t tileOffset, uint32_t length, uint32_t mod)
    {
        LocalTensor<int32_t> accLocal = bufAcc.Get<int32_t>();

        ZeroLocal(accLocal, length);
        EnqueueInputTile(tileOffset, length);
        for (uint32_t dIdx = 0; dIdx < this->D; ++dIdx) {
            const uint32_t gmOffset = dIdx * this->N + tileOffset;
            LocalTensor<int32_t> xLocal;
            LocalTensor<int32_t> keyLocal;
            LocalTensor<int32_t> keyShoupLocal;
            xLocal = inQueueX.DeQue<int32_t>();
            keyLocal = inQueueKey.DeQue<int32_t>();
            keyShoupLocal = inQueueKeyShoup.DeQue<int32_t>();

#if IP_DEBUG_STAGE != IP_DEBUG_STAGE_NONE
            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_X_D0 && dIdx == 0) {
                GlobalTensor<int32_t> xDirectGm;
                xDirectGm.SetGlobalBuffer(this->xBase + this->currentRnsBase + gmOffset, length);
                DataCopy(keyShoupLocal[0], xDirectGm[0], length);
                CopyOutLocal(keyShoupLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_KEY_D0 && dIdx == 0) {
                GlobalTensor<int32_t> keyDirectGm;
                keyDirectGm.SetGlobalBuffer(this->keyBase + this->currentRnsBase + gmOffset, length);
                DataCopy(keyShoupLocal[0], keyDirectGm[0], length);
                CopyOutLocal(keyShoupLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_KEY_SHOUP_D0 && dIdx == 0) {
                GlobalTensor<int32_t> keyShoupDirectGm;
                keyShoupDirectGm.SetGlobalBuffer(this->keyShoupBase + this->currentRnsBase + gmOffset, length);
                DataCopy(keyShoupLocal[0], keyShoupDirectGm[0], length);
                CopyOutLocal(keyShoupLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_TILING_MOD && dIdx == 0) {
                Duplicate(keyShoupLocal, static_cast<int32_t>(mod), length);
                CopyOutLocal(keyShoupLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_MULLO_D0 && dIdx == 0) {
                Mul(this->temp1, xLocal, keyLocal, length);
                CopyOutLocal(this->temp1, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_QHAT_D0 && dIdx == 0) {
                auto shoupU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
                auto twiceU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
                ShiftLeft(twiceU32, shoupU32, static_cast<uint32_t>(1), length);
                MulHiU32LocalVV(this->temp8, xLocal, keyShoupLocal, length);
                CopyOutLocal(this->temp8, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_SUB_D0 && dIdx == 0) {
                Mul(this->temp1, xLocal, keyLocal, length);
                auto shoupU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
                auto twiceU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
                ShiftLeft(twiceU32, shoupU32, static_cast<uint32_t>(1), length);
                MulHiU32LocalVV(this->temp8, xLocal, keyShoupLocal, length);
                Muls(this->temp4, this->temp8, static_cast<int32_t>(mod), length);
                Sub(this->temp5, this->temp1, this->temp4, length);
                CopyOutLocal(this->temp5, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }

            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_NORMALIZE_D0 && dIdx == 0) {
                Mul(this->temp1, xLocal, keyLocal, length);
                auto shoupU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
                auto twiceU32 = keyShoupLocal.template ReinterpretCast<uint32_t>();
                ShiftLeft(twiceU32, shoupU32, static_cast<uint32_t>(1), length);
                MulHiU32LocalVV(this->temp8, xLocal, keyShoupLocal, length);
                Muls(this->temp4, this->temp8, static_cast<int32_t>(mod), length);
                Sub(this->temp5, this->temp1, this->temp4, length);
                NormalizeMod(keyShoupLocal, this->temp5, mod, length);
                CopyOutLocal(keyShoupLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }
#endif
            if (dIdx + 1U < this->D) {
                const uint32_t nextGmOffset = (dIdx + 1U) * this->N + tileOffset;
                EnqueueInputTile(nextGmOffset, length);
            }
            VectorMulModShoup(keyShoupLocal, xLocal, keyLocal, keyShoupLocal, mod, length);
#if IP_DEBUG_STAGE != IP_DEBUG_STAGE_NONE
            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_SHOUP_TERM_D0 && dIdx == 0) {
                CopyOutLocal(keyShoupLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }
#endif
            AddModVec(accLocal, accLocal, keyShoupLocal, mod, length);
#if IP_DEBUG_STAGE != IP_DEBUG_STAGE_NONE
            if (IP_DEBUG_STAGE == IP_DEBUG_STAGE_ACC_D1 && dIdx == 1) {
                CopyOutLocal(accLocal, tileOffset, length);
                inQueueX.FreeTensor(xLocal);
                inQueueKey.FreeTensor(keyLocal);
                inQueueKeyShoup.FreeTensor(keyShoupLocal);
                return;
            }
#endif

            inQueueX.FreeTensor(xLocal);
            inQueueKey.FreeTensor(keyLocal);
            inQueueKeyShoup.FreeTensor(keyShoupLocal);
        }

        CopyOutLocal(accLocal, tileOffset, length);
    }

private:
    __aicore__ inline void EnqueueInputTile(uint32_t gmOffset, uint32_t length)
    {
        LocalTensor<int32_t> xLocal = inQueueX.AllocTensor<int32_t>();
        LocalTensor<int32_t> keyLocal = inQueueKey.AllocTensor<int32_t>();
        LocalTensor<int32_t> keyShoupLocal = inQueueKeyShoup.AllocTensor<int32_t>();
        DataCopy(xLocal[0], xGm[gmOffset], length);
        DataCopy(keyLocal[0], keyGm[gmOffset], length);
        DataCopy(keyShoupLocal[0], keyShoupGm[gmOffset], length);
        inQueueX.EnQue(xLocal);
        inQueueKey.EnQue(keyLocal);
        inQueueKeyShoup.EnQue(keyShoupLocal);
    }

private:
    __aicore__ inline void CopyOutLocal(const LocalTensor<int32_t>& src, uint32_t tileOffset, uint32_t length)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(int32_t)), 0, 0, 0};
        DataCopyPad(yGm[tileOffset], src[0], copyParams);
    }

private:
    __gm__ int32_t* xBase;
    __gm__ int32_t* keyBase;
    __gm__ int32_t* keyShoupBase;
    __gm__ int32_t* yBase;

    GlobalTensor<int32_t> xGm;
    GlobalTensor<int32_t> keyGm;
    GlobalTensor<int32_t> keyShoupGm;
    GlobalTensor<int32_t> yGm;

    TQue<QuePosition::VECIN, IP_BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, IP_BUFFER_NUM> inQueueKey;
    TQue<QuePosition::VECIN, IP_BUFFER_NUM> inQueueKeyShoup;
    TBuf<TPosition::VECCALC> bufAcc;
    TBuf<TPosition::VECCALC> bufA;
    TBuf<TPosition::VECCALC> bufB;
    TBuf<TPosition::VECCALC> bufC;
    TBuf<TPosition::VECCALC> bufD;
    TBuf<TPosition::VECCALC> bufE;
    TBuf<TPosition::VECCALC> bufF;
    TBuf<TPosition::VECCALC> bufG;
    TBuf<TPosition::VECCALC> bufH;

    LocalTensor<int32_t> temp1;
    LocalTensor<int32_t> temp2;
    LocalTensor<int32_t> temp3;
    LocalTensor<int32_t> temp4;
    LocalTensor<int32_t> temp5;
    LocalTensor<int32_t> temp6;
    LocalTensor<int32_t> temp7;
    LocalTensor<int32_t> temp8;
    LocalTensor<int32_t> vmmTemp1;
    LocalTensor<int32_t> vmmTemp2;
    LocalTensor<int32_t> vmmTemp3;
    LocalTensor<int32_t> vmmTemp4;

    uint32_t numRNS;
    uint32_t D;
    uint32_t N;
    uint32_t blockDim;
    uint32_t tileLength;
    uint32_t tileCapacity;
    uint64_t currentRnsBase;
    uint32_t qArrayCache[IP_KERNEL_MAX_RNS];

    TPipe pipe;
};

extern "C" __global__ __aicore__ void ip(GM_ADDR x,
                                         GM_ADDR key,
                                         GM_ADDR key_shoup,
                                         GM_ADDR y,
                                         GM_ADDR workspace,
                                         GM_ADDR tiling)
{
    (void)workspace;
    if (TILING_KEY_IS(1)) {
        GET_TILING_DATA_WITH_STRUCT(IPTilingData, tiling_data, tiling);
        KernelIP op;
        op.Init(x, key, key_shoup, y, &tiling_data);
        op.Process();
    }
}
