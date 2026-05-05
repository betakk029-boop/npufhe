#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BytesPerRepeat = 256;

template <class T1>
class KernelMulModShoup {
    public:
        __aicore__ inline KernelMulModShoup() {}
        __aicore__ inline void Init(GM_ADDR x1, GM_ADDR y, TPipe* pipeIn, 
                                    int32_t W, int32_t Wprime, int32_t q, 
                                    int32_t headCoreNum, int32_t headCoreLength, int32_t tailCoreNum, 
                                    int32_t tailCoreLength, int32_t headTileNum, int32_t headTileLength, 
                                    int32_t headLastTileLength, int32_t tailTileNum, 
                                    int32_t tailTileLength, int32_t tailLastTileLength, 
                                    int32_t lastValidCoreId, int32_t resInvalidLength, int32_t resTileNum) 
        {
            this->W = W;
            this->Wprime = Wprime;
            this->q = q;
            pipe = pipeIn;
            this->bufferNum = BUFFER_NUM;
            this->coreId = GetBlockIdx();
            this->globalBufferIndex = 0;
            this->coreLength = 0;
            if(this->coreId < headCoreNum){
                this->coreLength = headCoreLength;
                this->globalBufferIndex += this->coreId * headCoreLength;
                this->tileNum = headTileNum;
                this->tileLength = headTileLength;
                this->lastTileLength = headLastTileLength;
            }else{
                this->coreLength = tailCoreLength;
                this->globalBufferIndex += headCoreNum * headCoreLength + (this->coreId - headCoreNum) * tailCoreLength;
                this->tileNum = tailTileNum;
                this->tileLength = tailTileLength;
                this->lastTileLength = tailLastTileLength;
            }
            this->resInvalidLength = resInvalidLength;
            this->resTileNum = resTileNum;
            if(this->coreId == lastValidCoreId){
                this->isLastValidCore = true;
            }else{
                this->isLastValidCore = false;
            }
            this->dataNumPerRepeat = BytesPerRepeat / sizeof(T1);

            this->x1Gm.SetGlobalBuffer((__gm__ T1 *)x1 + this->globalBufferIndex, this->coreLength);
            this->yGm.SetGlobalBuffer((__gm__ T1 *)y + this->globalBufferIndex, this->coreLength);

            pipe->InitBuffer(inQueueX1, this->bufferNum, this->tileLength * sizeof(T1));
            pipe->InitBuffer(outQueueY, this->bufferNum, this->tileLength * sizeof(T1));

            pipe->InitBuffer(buffer1, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer2, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer3, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer4, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer5, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer6, this->tileLength * sizeof(T1));

            this->temp1 = buffer1.Get<T1>();
            this->temp2 = buffer2.Get<T1>();
            this->temp3 = buffer3.Get<T1>();
            this->temp4 = buffer4.Get<T1>();
            this->temp5 = buffer5.Get<T1>();
            this->temp6 = buffer6.Get<T1>();
        }

        __aicore__ inline void Process() {
            uint32_t tileOffset = 0;
            for(uint32_t i = 0; i < this->tileNum; ++i){
                CopyIn(tileOffset, this->tileLength);
                Compute(this->tileLength);
                CopyOut(tileOffset, this->tileLength);
                tileOffset += this->tileLength;
            }
            for(uint32_t i = 0; i < this->bufferNum; ++i){
                CopyIn(tileOffset, this->lastTileLength);
                Compute(this->lastTileLength);
                CopyOut(tileOffset, this->lastTileLength);
                tileOffset += this->lastTileLength;
            }
        }

        __aicore__ inline void CopyIn(uint32_t & tileOffset, uint32_t & length) {
            LocalTensor<T1> x1Local = inQueueX1.AllocTensor<T1>();

            DataCopy(x1Local[0], x1Gm[tileOffset], length);

            inQueueX1.EnQue(x1Local);
        }

        __aicore__ inline void Compute(uint32_t & length) {
            LocalTensor<T1> x1Local = inQueueX1.DeQue<T1>();
            LocalTensor<T1> yLocal = outQueueY.AllocTensor<T1>();

            // 1. 计算低32位
            // a * b
            Muls(yLocal, x1Local, this->W, length);

            // 2. 计算高32位
            Duplicate(this->temp2, MASK16, length);
            // a0 = a & MASK16
            tempAsUint16A = x1Local.template ReinterpretCast<uint16_t>();
            tempAsUint16B = this->temp2.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp3.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);
            // a1 = lshr32(a, 16)
            this->tempAsUint32A = x1Local.template ReinterpretCast<uint32_t>();
            this->tempAsUint32B = this->temp4.template ReinterpretCast<uint32_t>();
            ShiftRight(this->tempAsUint32B, this->tempAsUint32A, (uint32_t)16, length);
            // b0 = b & MASK16
            this->tValue = this->Wprime << 1;
            int32_t b0 = this->tValue & MASK16;
            // b1 = lshr32(b, 16)
            int32_t b1 = this->tValue >> 16;
            b1 = b1 & MASK16;

            // p0 = a0 * b0
            Muls(this->temp1, this->temp3, b0, length);
            // x  = a0 * b1
            Muls(this->temp2, this->temp3, b1, length);
            // y  = a1 * b0
            Muls(this->temp3, this->temp4, b0, length);
            // p2 = a1 * b1
            Muls(this->temp4, this->temp4, b1, length);

            // x_lo = x & MASK16
            Duplicate(x1Local, MASK16, length);
            tempAsUint16A = this->temp2.template ReinterpretCast<uint16_t>();
            tempAsUint16B = x1Local.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp5.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);
            // x_hi = lshr32(x, 16)
            this->tempAsUint32A = this->temp2.template ReinterpretCast<uint32_t>();
            ShiftRight(this->tempAsUint32A, this->tempAsUint32A, (uint32_t)16, length);
            // y_lo = y & MASK16
            tempAsUint16A = this->temp3.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp6.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);
            // y_hi = lshr32(y, 16)
            this->tempAsUint32A = this->temp3.template ReinterpretCast<uint32_t>();
            ShiftRight(this->tempAsUint32A, this->tempAsUint32A, (uint32_t)16, length);

            // sum_lo = x_lo + y_lo
            Add(this->temp5, this->temp5, this->temp6, length);
            // p1_low16 = sum_lo & MASK16
            tempAsUint16A = this->temp5.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp6.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);
            // carry16 = lshr32(sum_lo, 16)
            this->tempAsUint32A = this->temp5.template ReinterpretCast<uint32_t>();
            ShiftRight(this->tempAsUint32A, this->tempAsUint32A, (uint32_t)16, length);

            // p1_hi = x_hi + y_hi + carry16
            Add(this->temp2, this->temp2, this->temp3, length);
            Add(this->temp2, this->temp2, this->temp5, length);

            // tmp = p1_low16 << 16 
            this->tempAsUint32A = this->temp6.template ReinterpretCast<uint32_t>();
            this->tempAsUint32B = this->temp3.template ReinterpretCast<uint32_t>();
            ShiftLeft(this->tempAsUint32B, this->tempAsUint32A, (uint32_t)16, length);
            // lo  = p0 + tmp
            Add(this->temp5, this->temp1, this->temp3, length);

            // t1 = p0 & tmp
            tempAsUint16A = this->temp1.template ReinterpretCast<uint16_t>();
            tempAsUint16B = this->temp3.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp6.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);

            // t2 = (p0 | tmp) & (~lo)
            tempAsUint16C = this->temp1.template ReinterpretCast<uint16_t>();
            Or(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);
            tempAsUint16A = this->temp5.template ReinterpretCast<uint16_t>();
            Not(tempAsUint16A, tempAsUint16A, length * 2);
            tempAsUint16A = this->temp1.template ReinterpretCast<uint16_t>();
            tempAsUint16B = this->temp5.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp1.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);

            // car_mask = t1 And t2
            tempAsUint16A = this->temp6.template ReinterpretCast<uint16_t>();
            tempAsUint16B = this->temp1.template ReinterpretCast<uint16_t>();
            tempAsUint16C = this->temp1.template ReinterpretCast<uint16_t>();
            And(tempAsUint16C, tempAsUint16A, tempAsUint16B, length * 2);

            // carry_lo = lshr32(car_mask, 31)
            tempAsUint32A = this->temp1.template ReinterpretCast<uint32_t>();
            ShiftRight(tempAsUint32A, tempAsUint32A, (uint32_t)31, length);

            // hi = p2 + p1_hi + carry_lo
            Add(this->temp4, this->temp4, this->temp2, length);
            Add(this->temp1, this->temp1, this->temp4, length);

            // 3. c = (lo - t*q) mod 2^32  （int32 回绕） 
            // c  = lo - t * q_v
            Muls(this->temp1, this->temp1, this->q, length);
            Sub(this->temp1, yLocal, this->temp1, length);

            // 4. 归一到 [0,q)
            // 第一次
            // Adds(this->temp1, this->temp1, -this->q, length);
            this->tempAsUint32A = this->temp1.template ReinterpretCast<uint32_t>();
            this->tempAsUint32B = this->temp2.template ReinterpretCast<uint32_t>();
            ShiftRight(this->tempAsUint32B, this->tempAsUint32A, (uint32_t)31, length);
            Muls(this->temp2, this->temp2, this->q, length);
            Sub(this->temp1, this->temp1, this->temp2, length);
            // 第二次
            uint32_t cmpLength = (length + this->dataNumPerRepeat - 1) / this->dataNumPerRepeat * this->dataNumPerRepeat;
            this->tempAsUint8 = this->temp6.template ReinterpretCast<uint8_t>();
            CompareScalar(this->tempAsUint8, this->temp1, this->q, CMPMODE::GE, cmpLength);
            Adds(this->temp2, this->temp1, -this->q, length);
            this->tempAsFloatA = this->temp1.template ReinterpretCast<float>();
            this->tempAsFloatB = this->temp2.template ReinterpretCast<float>();
            this->tempAsFloatC = yLocal.template ReinterpretCast<float>();
            Select(this->tempAsFloatC, this->tempAsUint8, this->tempAsFloatB, this->tempAsFloatA, SELMODE::VSEL_TENSOR_TENSOR_MODE, length);

            inQueueX1.FreeTensor(x1Local);
            outQueueY.EnQue(yLocal);
        }

        __aicore__ inline void CopyOut(uint32_t & tileOffset, uint32_t & length) {
            LocalTensor<T1> yLocal = outQueueY.DeQue<T1>();

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(T1)), 0, 0, 0};
            DataCopyPad(yGm[tileOffset], yLocal[0], copyParams);
    
            outQueueY.FreeTensor(yLocal);
        }
    
    private:
        TPipe *pipe;
        TBuf<TPosition::VECCALC> buffer1, buffer2, buffer3, buffer4, buffer5, buffer6;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
        GlobalTensor<T1> x1Gm, yGm;
        LocalTensor<T1> temp1, temp2, temp3, temp4, temp5, temp6;
        LocalTensor<uint16_t> tempAsUint16A, tempAsUint16B, tempAsUint16C;
        LocalTensor<float> tempAsFloatA, tempAsFloatB, tempAsFloatC;
        LocalTensor<uint32_t> tempAsUint32A, tempAsUint32B;
        LocalTensor<uint8_t> tempAsUint8;
        uint32_t bufferNum;
        uint64_t coreId, globalBufferIndex, coreLength;
        uint32_t tileNum, tileLength, lastTileLength, resInvalidLength, resTileNum;
        bool isLastValidCore;
        uint32_t dataNumPerRepeat;

        int32_t W, Wprime, q, tValue;
        const int32_t MASK16 = 0xFFFF;
};

extern "C" __global__ __aicore__ void mul_mod_shoup(GM_ADDR a, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    if (TILING_KEY_IS(1)) { // TYPE 1
        GET_TILING_DATA_WITH_STRUCT(MulModShoupTilingData, tiling_data, tiling);
        TPipe pipe;
        KernelMulModShoup<int32_t> op;
        op.Init(a, y, &pipe, tiling_data.W, tiling_data.Wprime, tiling_data.q, tiling_data.headCoreNum, 
                tiling_data.headCoreLength, tiling_data.tailCoreNum, tiling_data.tailCoreLength, 
                tiling_data.headTileNum, tiling_data.headTileLength, tiling_data.headLastTileLength, 
                tiling_data.tailTileNum, tiling_data.tailTileLength, tiling_data.tailLastTileLength,
                tiling_data.lastValidCoreId, tiling_data.resInvalidLength, tiling_data.resTileNum);
        op.Process();
    }else if(TILING_KEY_IS(2)){

    }
}