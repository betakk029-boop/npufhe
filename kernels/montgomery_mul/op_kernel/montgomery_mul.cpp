#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BytesPerRepeat = 256;

// Montgomery乘法: MontMul(a, b) = a * b * R^(-1) mod q
// 其中 R = 2^31, mu = -q^(-1) mod R
// 算法参考Python版本的 compute_montgomery_elementwise

template <typename T>
class KernelMontgomeryMul {
public:
    __aicore__ inline KernelMontgomeryMul() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR q_mu, GM_ADDR q, GM_ADDR z,
        TPipe* pipeIn,
        int32_t L, int32_t N,
        int32_t headCoreNum, int32_t headCoreLength, int32_t tailCoreNum, int32_t tailCoreLength,
        int32_t headTileNum, int32_t headTileLength, int32_t headLastTileLength,
        int32_t tailTileNum, int32_t tailTileLength, int32_t tailLastTileLength,
        int32_t lastValidCoreId, int32_t resInvalidLength, int32_t resTileNum)
    {
        this->pipe = pipeIn;
        this->L = L;
        this->N = N;
        this->bufferNum = BUFFER_NUM;
        this->coreId = GetBlockIdx();
        this->blockDim = GetBlockNum();
        this->globalBufferIndex = 0;
        this->coreLength = 0;

        this->qPtr  = (__gm__ int32_t*)q;
        this->muPtr = (__gm__ int32_t*)q_mu;

        this->xBase = (__gm__ T*)x;
        this->yBase = (__gm__ T*)y;
        this->zBase = (__gm__ T*)z;

        this->dataNumPerRepeat = BytesPerRepeat / sizeof(T);

        if (static_cast<uint64_t>(this->coreId) < static_cast<uint64_t>(headCoreNum)) {
            this->coreLength = headCoreLength;
            this->globalBufferIndex = static_cast<uint64_t>(this->coreId) * headCoreLength;
            this->tileNum = headTileNum;
            this->tileLength = headTileLength;
            this->lastTileLength = headLastTileLength;
        } else {
            this->coreLength = tailCoreLength;
            this->globalBufferIndex = static_cast<uint64_t>(headCoreNum) * headCoreLength +
                                     (static_cast<uint64_t>(this->coreId) - headCoreNum) * tailCoreLength;
            this->tileNum = tailTileNum;
            this->tileLength = tailTileLength;
            this->lastTileLength = tailLastTileLength;
        }

        this->resInvalidLength = resInvalidLength;
        this->resTileNum = resTileNum;
        this->lastValidCoreId = lastValidCoreId;
        this->isLastValidCore = (static_cast<int32_t>(this->coreId) == lastValidCoreId);

        if (this->tileLength == 0) {
            return;
        }
        
        this->xGm.SetGlobalBuffer(this->xBase + this->globalBufferIndex, this->coreLength);
        this->yGm.SetGlobalBuffer(this->yBase + this->globalBufferIndex, this->coreLength);
        this->zGm.SetGlobalBuffer(this->zBase + this->globalBufferIndex, this->coreLength);

        this->tileCapacity = (this->tileLength + this->dataNumPerRepeat - 1) / this->dataNumPerRepeat * this->dataNumPerRepeat;

        this->pipe->InitBuffer(inQueueX, this->bufferNum, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(inQueueY, this->bufferNum, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(outQueueZ, this->bufferNum, this->tileCapacity * sizeof(T));

        this->pipe->InitBuffer(buf1, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(buf2, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(buf3, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(buf4, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(buf5, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(buf6, this->tileCapacity * sizeof(T));
        this->pipe->InitBuffer(buf7, this->tileCapacity * sizeof(T));
        this->temp1 = buf1.Get<T>();
        this->temp2 = buf2.Get<T>();
        this->temp3 = buf3.Get<T>();
        this->temp4 = buf4.Get<T>();
        this->temp5 = buf5.Get<T>();
        this->temp6 = buf6.Get<T>();
        this->temp7 = buf7.Get<T>();
    }

    __aicore__ inline void Process() {
        if (this->tileLength == 0 || this->coreLength == 0) {
            return;
        }
        if (static_cast<int32_t>(this->coreId) > this->lastValidCoreId) {
            return;
        }

        uint32_t tileOffset = 0;
        for (uint32_t i = 0; i < this->tileNum; ++i) {
            CopyIn(tileOffset, this->tileLength);
            Compute(this->tileLength, this->globalBufferIndex + tileOffset);
            CopyOut(tileOffset, this->tileLength);
            tileOffset += this->tileLength;
        }
        
        if (this->lastTileLength > 0) {
            for (uint32_t i = 0; i < this->bufferNum; ++i) {
                if (this->isLastValidCore && i >= this->resTileNum) {
                    // Skip invalid tiles at the end if needed
                }
                CopyIn(tileOffset, this->lastTileLength);
                Compute(this->lastTileLength, this->globalBufferIndex + tileOffset);
                CopyOut(tileOffset, this->lastTileLength);
                tileOffset += this->lastTileLength;
            }
        }
    }

    __aicore__ inline void CopyIn(uint32_t tileOffset, uint32_t length) {
        LocalTensor<T> xL = inQueueX.AllocTensor<T>();
        LocalTensor<T> yL = inQueueY.AllocTensor<T>();
        DataCopy(xL[0], xGm[tileOffset], length);
        DataCopy(yL[0], yGm[tileOffset], length);
        inQueueX.EnQue(xL);
        inQueueY.EnQue(yL);
    }

    // ===== Helpers: low16 / high16 extraction under u32 semantics =====
    __aicore__ inline void U32Lo16(LocalTensor<T>& out, const LocalTensor<T>& in, uint32_t length)
    {
        auto in_u32  = in.template ReinterpretCast<uint32_t>();
        auto out_u32 = out.template ReinterpretCast<uint32_t>();
        ShiftLeft(out_u32, in_u32, (uint32_t)16, length);
        ShiftRight(out_u32, out_u32, (uint32_t)16, length);
    }

    __aicore__ inline void U32Hi16(LocalTensor<T>& out, const LocalTensor<T>& in, uint32_t length)
    {
        auto in_u32  = in.template ReinterpretCast<uint32_t>();
        auto out_u32 = out.template ReinterpretCast<uint32_t>();
        ShiftRight(out_u32, in_u32, (uint32_t)16, length);
    }
    // hiOut = mulhi_u32(aLocal, bLocal)  (u32 语义，高 32 位)
    // Scratch: temp2~temp7（不使用 hiOut 作为 scratch）
 __aicore__ inline void MulHiU32_VV(LocalTensor<T>& hiOut,
                                    const LocalTensor<T>& aLocal,
                                    const LocalTensor<T>& bLocal,
                                    uint32_t length)
    {
        // temp3: a0 (lo16)
        // temp4: a1 (hi16)
        // temp5: b0 (lo16)  -> later reused as y_lo / sum_lo / carry16 / lo / ~lo
        // temp6: b1 (hi16)  -> later reused as y / y_hi / t1 / carry
        // temp7: p0
        // temp2: x / (p0|tmp) / t2

        // a0/a1
        U32Lo16(this->temp3, aLocal, length); // a0
        U32Hi16(this->temp4, aLocal, length); // a1

        // b0/b1
        U32Lo16(this->temp5, bLocal, length); // b0
        U32Hi16(this->temp6, bLocal, length); // b1

        // p0 = a0*b0
        Mul(this->temp7, this->temp3, this->temp5, length);

        // p2 = a1*b1  (directly into hiOut)
        Mul(hiOut, this->temp4, this->temp6, length);

        // x = a0*b1 -> temp2
        Mul(this->temp2, this->temp3, this->temp6, length);

        // y = a1*b0 -> temp6 (reuse)
        Mul(this->temp6, this->temp4, this->temp5, length);

        // x_lo -> temp3 (reuse a0), x_hi -> temp4 (reuse a1)
        U32Lo16(this->temp3, this->temp2, length); // x_lo
        U32Hi16(this->temp4, this->temp2, length); // x_hi

        // y_lo -> temp5 (reuse b0), y_hi in-place temp6
        U32Lo16(this->temp5, this->temp6, length); // y_lo (store)
        U32Hi16(this->temp6, this->temp6, length); // y_hi (overwrite y)

        // sum_lo = x_lo + y_lo  -> temp5
        Add(this->temp5, this->temp5, this->temp3, length);

        // p1_low16 = low16(sum_lo) -> temp3
        U32Lo16(this->temp3, this->temp5, length);

        // carry16 = sum_lo >>16 -> temp5 (in-place)
        {
            auto sum_u32 = this->temp5.template ReinterpretCast<uint32_t>();
            ShiftRight(sum_u32, sum_u32, (uint32_t)16, length);
        }
        // p1_hi = x_hi + y_hi + carry16 -> temp4
        Add(this->temp4, this->temp4, this->temp6, length);
        Add(this->temp4, this->temp4, this->temp5, length);

        // tmp = p1_low16 <<16 -> temp3
        {
            auto tmp_u32 = this->temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmp_u32, tmp_u32, (uint32_t)16, length);
        }

        // lo = p0 + tmp -> temp5
        Add(this->temp5, this->temp7, this->temp3, length);

        // carry = carry_out(p0 + tmp)  -> temp6 (0/1)
        // t1 = p0 & tmp -> temp6
        {
            auto p0_u16  = this->temp7.template ReinterpretCast<uint16_t>();
            auto tmp_u16 = this->temp3.template ReinterpretCast<uint16_t>();
            auto t1_u16  = this->temp6.template ReinterpretCast<uint16_t>();
            And(t1_u16, p0_u16, tmp_u16, length * 2);
        }

        // t2 = (p0 | tmp) & (~lo) -> temp2
        {
            auto p0_u16  = this->temp7.template ReinterpretCast<uint16_t>();
            auto tmp_u16 = this->temp3.template ReinterpretCast<uint16_t>();
            auto t2_u16  = this->temp2.template ReinterpretCast<uint16_t>();

            // t2 = p0 | tmp
            Or(t2_u16, p0_u16, tmp_u16, length * 2);

            // ~lo (in-place on temp5)
            auto lo_u16 = this->temp5.template ReinterpretCast<uint16_t>();
            Not(lo_u16, lo_u16, length * 2);

            // t2 &= ~lo
            And(t2_u16, t2_u16, lo_u16, length * 2);
        }

        // car_mask = t1 | t2 -> temp6
        {
            auto t1_u16 = this->temp6.template ReinterpretCast<uint16_t>();
            auto t2_u16 = this->temp2.template ReinterpretCast<uint16_t>();
            Or(t1_u16, t1_u16, t2_u16, length * 2);

            auto car_u32 = this->temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(car_u32, car_u32, (uint32_t)31, length); // carry (0/1)
        }

        // hiOut = p2 + p1_hi + carry
        Add(hiOut, hiOut, this->temp4, length);
        Add(hiOut, hiOut, this->temp6, length);
    }

    // hiOut = mulhi_u32(aLocal, b_scalar_u32)  (u32 语义，高 32 位)
    __aicore__ inline void MulHiU32_VS(LocalTensor<T>& hiOut,
                                    const LocalTensor<T>& aLocal,
                                    uint32_t b_scalar_u32,
                                    uint32_t length)
    {
        static_assert(sizeof(T) == 4, "MulHiU32_VS expects 32-bit lane type");
        if (length == 0) { return; }

        const int32_t b0 = (int32_t)(b_scalar_u32 & 0xFFFFu);
        const int32_t b1 = (int32_t)((b_scalar_u32 >> 16) & 0xFFFFu);

        // a0 -> temp6, a1 -> temp7
        U32Lo16(this->temp6, aLocal, length);   // temp6 = a0
        U32Hi16(this->temp7, aLocal, length);   // temp7 = a1

        // p0 = a0*b0 -> temp2
        Muls(this->temp2, this->temp6, b0, length);

        // carry0 = p0 >> 16 -> hiOut (scratch)
        {
            auto p0_u32 = this->temp2.template ReinterpretCast<uint32_t>();
            auto c0_u32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c0_u32, p0_u32, (uint32_t)16, length); // dst!=src
        }

        // x_full = a0*b1 -> temp6
        Muls(this->temp6, this->temp6, b1, length);
        // x_hi -> temp2, x_lo -> temp6
        U32Hi16(this->temp2, this->temp6, length); // temp2 = x_hi
        U32Lo16(this->temp6, this->temp6, length); // temp6 = x_lo

        // y_full = a1*b0 -> temp7
        Muls(this->temp7, this->temp7, b0, length);
        // y_hi -> temp7, y_lo -> hiOut (overwrite carry0 after used)
        U32Lo16(hiOut, this->temp7, length);        // hiOut = y_lo
        Add(this->temp6, this->temp6, hiOut, length); // temp6 = x_lo + y_lo
        Add(this->temp6, this->temp6, hiOut, 0);      // no-op placeholder (delete if not needed)

        // 把 carry0 加进去：carry0 之前在 hiOut，但已被 y_lo 覆盖了
        // 所以这里重新计算 carry0（不占 temp8）：carry0 = (a0*b0)>>16
        // 重新取 a0 到 hiOut，再乘 b0，再 >>16
        U32Lo16(hiOut, aLocal, length);              // hiOut = a0
        Muls(hiOut, hiOut, b0, length);              // hiOut = p0
        {
            auto p0_u32 = hiOut.template ReinterpretCast<uint32_t>();
            auto c0_u32 = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c0_u32, p0_u32, (uint32_t)16, length); // hiOut = carry0
        }
        Add(this->temp6, this->temp6, hiOut, length); // temp6 = x_lo + y_lo + carry0

        // carry16 = sum_lo >> 16 -> hiOut
        {
            auto sumlo_u32 = this->temp6.template ReinterpretCast<uint32_t>();
            auto c16_u32   = hiOut.template ReinterpretCast<uint32_t>();
            ShiftRight(c16_u32, sumlo_u32, (uint32_t)16, length); // dst!=src
        }

        // y_hi -> temp7
        U32Hi16(this->temp7, this->temp7, length); // temp7 = y_hi  (注意：这里 in/out 同一个 temp7，会走你当前 U32Hi16 的 ShiftRight(dst,src) 形式，OK)

        // cross_hi = x_hi + y_hi + carry16 -> temp2
        Add(this->temp2, this->temp2, this->temp7, length);
        Add(this->temp2, this->temp2, hiOut,        length);

        // p2 = a1*b1 -> hiOut
        U32Hi16(hiOut, aLocal, length);          // hiOut = a1
        Muls(hiOut, hiOut, b1, length);          // hiOut = p2
        Add(hiOut, hiOut, this->temp2, length);  // hiOut += cross_hi
    }




    __aicore__ inline void Compute(uint32_t length, uint64_t tileGlobalOffset) {
        LocalTensor<T> xL = inQueueX.DeQue<T>();
        LocalTensor<T> yL = inQueueY.DeQue<T>();
        LocalTensor<T> zL = outQueueZ.AllocTensor<T>();

        uint32_t currentRelOffset = 0;
        while (currentRelOffset < length) {
            uint64_t currentGlobalIdx = tileGlobalOffset + currentRelOffset;
            uint32_t l = static_cast<uint32_t>(currentGlobalIdx / this->N);
            uint64_t rowEnd = static_cast<uint64_t>(l + 1) * this->N;
            uint64_t stepEnd = (tileGlobalOffset + length < rowEnd) ? (tileGlobalOffset + length) : rowEnd;
            uint32_t stepLen = static_cast<uint32_t>(stepEnd - currentGlobalIdx);
            
            int32_t qv = qPtr[l];
            int32_t muv = muPtr[l];
            
            ComputeStep(zL[currentRelOffset], xL[currentRelOffset], yL[currentRelOffset], stepLen, qv, muv);
            
            currentRelOffset += stepLen;
        }

        inQueueX.FreeTensor(xL);
        inQueueY.FreeTensor(yL);
        outQueueZ.EnQue(zL);
    }

    __aicore__ inline void ComputeStep(LocalTensor<T> zL,
                                    LocalTensor<T> xL,
                                    LocalTensor<T> yL,
                                    uint32_t length,
                                    int32_t qv,
                                    int32_t muv)
    {
        if (length == 0) { return; }

        constexpr int32_t MASK31 = 0x7FFFFFFF;

        // ===== Step 1: T_lo = a * b (low32) -> temp1 =====
        Mul(this->temp1, xL, yL, length);

        // Reuse the output tile as the long-lived T_hi scratch so the default
        // kernel does not need an 8th dedicated temp buffer.
        MulHiU32_VV(zL, xL, yL, length);


        // ===== Step 3: m = ((T_lo & MASK31) * mu) & MASK31 =====
        // 用 temp2 做 MASK31，避免额外长生命周期 scratch
        Duplicate(this->temp2, MASK31, length);

        auto tlo_u32 = this->temp1.template ReinterpretCast<uint32_t>();
        auto tmp_u32 = this->temp3.template ReinterpretCast<uint32_t>(); // tmp in temp3

        // tmp = T_lo & MASK31  （你原来用移位清 bit31，也可继续；这里保留你的写法）
        ShiftLeft(tmp_u32, tlo_u32, (uint32_t)1, length);
        ShiftRight(tmp_u32, tmp_u32, (uint32_t)1, length);

        // tmp = tmp * mu
        auto tmp_i32 = this->temp3.template ReinterpretCast<int32_t>();
        Muls(tmp_i32, tmp_i32, (int32_t)muv, length);

        // m = tmp & MASK31
        tmp_u32 = this->temp3.template ReinterpretCast<uint32_t>();
        ShiftLeft(tmp_u32, tmp_u32, (uint32_t)1, length);
        ShiftRight(tmp_u32, tmp_u32, (uint32_t)1, length);
        // m 现在在 temp3

        // ===== Step 4: mq_lo, mq_hi =====
        // mq_lo = m*q -> temp4
        Muls(this->temp4, this->temp3, qv, length);

        // mq_hi = mulhi(m,q) -> temp5
        // 此时 temp2 空闲，可给 VS 当 scratch，且 VS 不会写 temp4
        MulHiU32_VS(this->temp5, this->temp3, (uint32_t)qv, length);

        // ===== Step 5: u = (T + m*q) / R  (R=2^31), benchmark-compatible =====
        // ---------- carry32 = carry_out_32(T_lo + mq_lo) ----------
        // 先算 lo_sum = lo16(T_lo) + lo16(mq_lo)
        U32Lo16(this->temp6, this->temp1, length); // temp6 = tlo_lo
        U32Lo16(this->temp7, this->temp4, length); // temp7 = mqlo_lo
        Add(this->temp2, this->temp6, this->temp7, length); // temp2 = lo_sum (0..0x1FFFE)

        // carry16 = lo_sum >> 16  -> temp6
        {
            auto lo_sum_u32  = this->temp2.template ReinterpretCast<uint32_t>();
            auto carry16_u32 = this->temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carry16_u32, lo_sum_u32, (uint32_t)16, length); // dst!=src
        }

        // hi_sum = hi16(T_lo) + hi16(mq_lo) + carry16  -> temp2
        U32Hi16(this->temp7, this->temp1, length); // temp7 = tlo_hi
        U32Hi16(this->temp2, this->temp4, length); // temp2 = mqlo_hi (overwrite lo_sum; OK)

        Add(this->temp2, this->temp7, this->temp2, length); // temp2 = tlo_hi + mqlo_hi
        Add(this->temp2, this->temp2, this->temp6, length); // temp2 += carry16

        // carry32 = hi_sum >> 16  -> temp6 (0/1)
        {
            auto hi_sum_u32  = this->temp2.template ReinterpretCast<uint32_t>();
            auto carry32_u32 = this->temp6.template ReinterpretCast<uint32_t>();
            ShiftRight(carry32_u32, hi_sum_u32, (uint32_t)16, length); // dst!=src
        }

        // ---------- sum_bit_31 = lshr32(sum_low, 31) ----------
        // sum_low = T_lo + mq_lo -> temp2
        Add(this->temp2, this->temp1, this->temp4, length);

        // sum_bit_31 -> temp7 (0/1)
        {
            auto sum_low_u32   = this->temp2.template ReinterpretCast<uint32_t>();
            auto sum_bit31_u32 = this->temp7.template ReinterpretCast<uint32_t>();
            ShiftRight(sum_bit31_u32, sum_low_u32, (uint32_t)31, length); // dst!=src
        }

        // ---------- low_part_contrib = (carry32<<1) + sum_bit_31 ----------
        // (carry32 << 1) -> temp2
        {
            auto carry32_u32 = this->temp6.template ReinterpretCast<uint32_t>();
            auto tmp_u32     = this->temp2.template ReinterpretCast<uint32_t>();
            ShiftLeft(tmp_u32, carry32_u32, (uint32_t)1, length); // dst!=src
        }
        Add(this->temp2, this->temp2, this->temp7, length); // temp2 = low_part_contrib

        // ---------- high_part_contrib = (T_hi + mq_hi) << 1 ----------
        // high_sum = T_hi + mq_hi -> temp6
        Add(this->temp6, zL, this->temp5, length);

        // high_part_contrib -> temp7 (避免原地 ShiftLeft)
        {
            auto high_sum_u32  = this->temp6.template ReinterpretCast<uint32_t>();
            auto high_part_u32 = this->temp7.template ReinterpretCast<uint32_t>();
            ShiftLeft(high_part_u32, high_sum_u32, (uint32_t)1, length); // dst!=src
        }

        // ---------- u = high_part_contrib + low_part_contrib ----------
        Add(this->temp1, this->temp7, this->temp2, length); // temp1 = u

        // ===== Step 6: Normalize (你原逻辑) =====
        Adds(this->temp1, this->temp1, -qv, length);

        // mask = lshr32(t, 31)  -> 1 if t is negative else 0
        {
            auto t_u32    = this->temp1.template ReinterpretCast<uint32_t>();
            auto mask_u32 = this->temp2.template ReinterpretCast<uint32_t>();
            ShiftRight(mask_u32, t_u32, (uint32_t)31, length);   // dst!=src
        }

        // mask*q  (mask is 0/1)
        {
            auto mask_i32 = this->temp2.template ReinterpretCast<int32_t>();
            Muls(mask_i32, mask_i32, qv, length);
        }

        // z = t + mask*q
        Add(zL, this->temp1, this->temp2, length);
    }


    __aicore__ inline void CopyOut(uint32_t tileOffset, uint32_t length) {
        LocalTensor<T> zL = outQueueZ.DeQue<T>();

        DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(T)), 0, 0, 0};
        DataCopyPad(zGm[tileOffset], zL[0], copyParams);

        outQueueZ.FreeTensor(zL);
    }

private:
    TPipe* pipe;
    uint32_t bufferNum;

    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN,  BUFFER_NUM> inQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueZ;

    GlobalTensor<T> xGm, yGm, zGm;
    __gm__ T* xBase;
    __gm__ T* yBase;
    __gm__ T* zBase;
    __gm__ int32_t* qPtr;
    __gm__ int32_t* muPtr;

    int32_t L, N;
    uint32_t tileNum, tileLength, lastTileLength;
    uint32_t tileCapacity;
    int32_t lastValidCoreId;
    uint32_t resInvalidLength, resTileNum;
    uint64_t globalBufferIndex, coreLength;
    bool isLastValidCore;
    uint64_t coreId;
    uint64_t blockDim;
    uint32_t dataNumPerRepeat;

    TBuf<TPosition::VECCALC> buf1, buf2, buf3, buf4, buf5, buf6, buf7;
    LocalTensor<T> temp1, temp2, temp3, temp4, temp5, temp6, temp7;
};

extern "C" __global__ __aicore__
void montgomery_mul(GM_ADDR x, GM_ADDR y, GM_ADDR q_mu, GM_ADDR q, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    if (TILING_KEY_IS(1)) {
        GET_TILING_DATA_WITH_STRUCT(MontgomeryMulTilingData, td, tiling);
        TPipe pipe;
        KernelMontgomeryMul<int32_t> op;
        op.Init(x, y, q_mu, q, z, &pipe,
                td.L, td.N,
                td.headCoreNum, td.headCoreLength, td.tailCoreNum, td.tailCoreLength,
                td.headTileNum, td.headTileLength, td.headLastTileLength,
                td.tailTileNum, td.tailTileLength, td.tailLastTileLength,
                td.lastValidCoreId, td.resInvalidLength, td.resTileNum);
        op.Process();
    }
}
