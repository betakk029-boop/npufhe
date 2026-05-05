#include "kernel_operator.h"

using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;

template <class T1>
class KernelAddModForType1 { // int32_t
    public:
        __aicore__ inline KernelAddModForType1() {}
        __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR y, TPipe* pipeIn, 
                                    int32_t headCoreNum, int32_t headCoreLength, int32_t tailCoreNum, 
                                    int32_t tailCoreLength, int32_t headTileNum, int32_t headTileLength, 
                                    int32_t headLastTileLength, int32_t tailTileNum, int32_t tailTileLength, 
                                    int32_t tailLastTileLength, int32_t lastValidCoreId, 
                                    int32_t resInvalidLength, int32_t resTileNum) 
        {
            pipe = pipeIn;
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

            this->x1Gm.SetGlobalBuffer((__gm__ T1 *)x1 + this->globalBufferIndex, this->coreLength);
            this->x2Gm.SetGlobalBuffer((__gm__ T1 *)x2, 1);
            this->x3Gm.SetGlobalBuffer((__gm__ T1 *)x3, 1);
            this->yGm.SetGlobalBuffer((__gm__ T1 *)y + this->globalBufferIndex, this->coreLength);

            pipe->InitBuffer(inQueueX1, BUFFER_NUM, this->tileLength * sizeof(T1));
            pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(T1));

            pipe->InitBuffer(buffer1, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer2, this->tileLength * sizeof(T1));

            this->temp1 = buffer1.Get<T1>();
            this->temp2 = buffer2.Get<T1>();

            this->b = this->x2Gm.GetValue(0);
            this->q = this->x3Gm.GetValue(0);
        }

        __aicore__ inline void Process() {
            int32_t tileOffset = 0;
            for(int32_t i = 0; i < this->tileNum; ++i){
                CopyIn(tileOffset, this->tileLength);
                Compute(this->tileLength);
                CopyOut(tileOffset, this->tileLength);
                tileOffset += this->tileLength;
            }
            for(int32_t i = 0; i < BUFFER_NUM; ++i){
                CopyIn(tileOffset, this->lastTileLength);
                Compute(this->lastTileLength);
                CopyOut(tileOffset, this->lastTileLength);
                tileOffset += this->lastTileLength;
            }
        }

        __aicore__ inline void CopyIn(int32_t & tileOffset, int32_t & length) {
            LocalTensor<T1> x1Local = inQueueX1.AllocTensor<T1>();

            DataCopy(x1Local[0], x1Gm[tileOffset], length);

            inQueueX1.EnQue(x1Local);
        }

        __aicore__ inline void Compute(int32_t & length) {
            LocalTensor<T1> x1Local = inQueueX1.DeQue<T1>();
            LocalTensor<T1> yLocal = outQueueY.AllocTensor<T1>();

            Adds(this->temp1, x1Local, this->b, length);

            Adds(this->temp1, this->temp1, -(this->q), length);

            ShiftRight(this->temp2, this->temp1, 31, length);

            Muls(this->temp2, this->temp2, this->q, length);

            Sub(yLocal, this->temp1, this->temp2, length);
            
            inQueueX1.FreeTensor(x1Local);
            outQueueY.EnQue(yLocal);
        }

        __aicore__ inline void CopyOut(int32_t & tileOffset, int32_t & length) {
            LocalTensor<T1> yLocal = outQueueY.DeQue<T1>();

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(T1)), 0, 0, 0};
            DataCopyPad(yGm[tileOffset], yLocal[0], copyParams);

            outQueueY.FreeTensor(yLocal);
        }
    
    private:
        TPipe *pipe;
        TBuf<TPosition::VECCALC> buffer1, buffer2;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
        GlobalTensor<T1> x1Gm, x2Gm, x3Gm, yGm;
        LocalTensor<T1> temp1, temp2;
        int32_t b, q;
        int64_t coreId, globalBufferIndex, coreLength;
        int32_t tileNum, tileLength, lastTileLength, resInvalidLength, resTileNum;
};

template <class T1>
class KernelAddModForType2 { // int32_t
    public:
        __aicore__ inline KernelAddModForType2() {}
        __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR y, TPipe* pipeIn, 
                                    int32_t headCoreNum, int32_t headCoreLength, int32_t tailCoreNum, 
                                    int32_t tailCoreLength, int32_t headTileNum, int32_t headTileLength, 
                                    int32_t headLastTileLength, int32_t tailTileNum, int32_t tailTileLength, 
                                    int32_t tailLastTileLength, int32_t lastValidCoreId, 
                                    int32_t resInvalidLength, int32_t resTileNum) 
        {
            pipe = pipeIn;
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

            this->x1Gm.SetGlobalBuffer((__gm__ T1 *)x1 + this->globalBufferIndex, this->coreLength);
            this->x2Gm.SetGlobalBuffer((__gm__ T1 *)x2 + this->globalBufferIndex, this->coreLength);
            this->x3Gm.SetGlobalBuffer((__gm__ T1 *)x3, 1);
            this->yGm.SetGlobalBuffer((__gm__ T1 *)y + this->globalBufferIndex, this->coreLength);

            pipe->InitBuffer(inQueueX1, BUFFER_NUM, this->tileLength * sizeof(T1));
            pipe->InitBuffer(inQueueX2, BUFFER_NUM, this->tileLength * sizeof(T1));
            pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(T1));

            pipe->InitBuffer(buffer1, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer2, this->tileLength * sizeof(T1));

            this->temp1 = buffer1.Get<T1>();
            this->temp2 = buffer2.Get<T1>();

            this->q = this->x3Gm.GetValue(0);
        }

        __aicore__ inline void Process() {
            int32_t tileOffset = 0;
            for(int32_t i = 0; i < this->tileNum; ++i){
                CopyIn(tileOffset, this->tileLength);
                Compute(this->tileLength);
                CopyOut(tileOffset, this->tileLength);
                tileOffset += this->tileLength;
            }
            for(int32_t i = 0; i < BUFFER_NUM; ++i){
                CopyIn(tileOffset, this->lastTileLength);
                Compute(this->lastTileLength);
                CopyOut(tileOffset, this->lastTileLength);
                tileOffset += this->lastTileLength;
            }
        }

        __aicore__ inline void CopyIn(int32_t & tileOffset, int32_t & length) {
            LocalTensor<T1> x1Local = inQueueX1.AllocTensor<T1>();
            LocalTensor<T1> x2Local = inQueueX2.AllocTensor<T1>();

            DataCopy(x1Local[0], x1Gm[tileOffset], length);
            DataCopy(x2Local[0], x2Gm[tileOffset], length);

            inQueueX1.EnQue(x1Local);
            inQueueX2.EnQue(x2Local);
        }

        __aicore__ inline void Compute(int32_t & length) {
            LocalTensor<T1> x1Local = inQueueX1.DeQue<T1>();
            LocalTensor<T1> x2Local = inQueueX2.DeQue<T1>();
            LocalTensor<T1> yLocal = outQueueY.AllocTensor<T1>();

            Add(this->temp1, x1Local, x2Local, length);

            Adds(this->temp1, this->temp1, -(this->q), length);

            ShiftRight(this->temp2, this->temp1, 31, length);

            Muls(this->temp2, this->temp2, this->q, length);

            Sub(yLocal, this->temp1, this->temp2, length);
            
            inQueueX1.FreeTensor(x1Local);
            inQueueX2.FreeTensor(x2Local);
            outQueueY.EnQue(yLocal);
        }

        __aicore__ inline void CopyOut(int32_t & tileOffset, int32_t & length) {
            LocalTensor<T1> yLocal = outQueueY.DeQue<T1>();

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(T1)), 0, 0, 0};
            DataCopyPad(yGm[tileOffset], yLocal[0], copyParams);

            outQueueY.FreeTensor(yLocal);
        }
    
    private:
        TPipe *pipe;
        TBuf<TPosition::VECCALC> buffer1, buffer2;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1, inQueueX2;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
        GlobalTensor<T1> x1Gm, x2Gm, x3Gm, yGm;
        LocalTensor<T1> temp1, temp2;
        int32_t b, q;
        int64_t coreId, globalBufferIndex, coreLength;
        int32_t tileNum, tileLength, lastTileLength, resInvalidLength, resTileNum;
};

template <class T1>
class KernelAddModForType3 { // int32_t
    public:
        __aicore__ inline KernelAddModForType3() {}
        __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR y, TPipe* pipeIn, 
                                    int32_t groupLength, int32_t headCoreNum, int32_t tailCoreNum, 
                                    int32_t headCoreGroupNum, int32_t tailCoreGroupNum, 
                                    int32_t tileNum, int32_t tileLength, int32_t lastTileLength,
                                    int32_t invalidLength, int32_t resTileNum, int32_t invalidLenPerResTile) 
        {
            pipe = pipeIn;
            this->coreId = GetBlockIdx();
            this->globalBufferIndex = 0;
            this->coreLength = 0;
            this->groupLength = groupLength;

            this->tileNum = tileNum;
            this->tileLength = tileLength;
            this->lastTileLength = lastTileLength;
            this->invalidLength = invalidLength;
            this->resTileNum = resTileNum;
            this->invalidLenPerResTile = invalidLenPerResTile;

            if(this->coreId < headCoreNum){
                this->groupNum = headCoreGroupNum;
                this->bqIndex = this->coreId * headCoreGroupNum;
                this->coreLength = headCoreGroupNum * groupLength;
                this->globalBufferIndex = this->coreId * (headCoreGroupNum * groupLength);
            }else{
                this->groupNum = tailCoreGroupNum;
                this->bqIndex = headCoreNum * headCoreGroupNum + (this->coreId - headCoreNum) * tailCoreGroupNum;
                this->coreLength = tailCoreGroupNum * groupLength;
                this->globalBufferIndex = headCoreNum * (headCoreGroupNum * groupLength) + (this->coreId - headCoreNum) * (tailCoreGroupNum * groupLength);
            }

            this->x1Gm.SetGlobalBuffer((__gm__ T1 *)x1 + this->globalBufferIndex, this->coreLength);
            this->x2Gm.SetGlobalBuffer((__gm__ T1 *)x2 + this->bqIndex, this->groupNum);
            this->x3Gm.SetGlobalBuffer((__gm__ T1 *)x3 + this->bqIndex, this->groupNum);
            this->yGm.SetGlobalBuffer((__gm__ T1 *)y + this->globalBufferIndex, this->coreLength);

            pipe->InitBuffer(inQueueX1, BUFFER_NUM, this->tileLength * sizeof(T1));
            pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(T1));

            pipe->InitBuffer(buffer1, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer2, this->tileLength * sizeof(T1));

            this->temp1 = buffer1.Get<T1>();
            this->temp2 = buffer2.Get<T1>();
        }

        __aicore__ inline void Process() {
            int32_t tileOffset = 0, groupOffset = 0;
            for(int32_t g = 0; g < this->groupNum; ++g){
                this->b = this->x2Gm.GetValue(g);
                this->q = this->x3Gm.GetValue(g);
                tileOffset = 0;

                for(int32_t i = 0; i < this->tileNum; ++i){
                    CopyIn(groupOffset, tileOffset, this->tileLength);
                    Compute(this->tileLength);
                    CopyOut(groupOffset, tileOffset, this->tileLength);
                    tileOffset += this->tileLength;
                }

                for(uint32_t k = 0; k < BUFFER_NUM; ++k){
                    if(k < this->resTileNum - 1){
                        CopyIn(groupOffset, tileOffset, this->lastTileLength);
                        Compute(this->lastTileLength);
                        CopyOut(groupOffset, tileOffset, this->lastTileLength);
                        tileOffset += this->lastTileLength;
                    }else if(k == this->resTileNum - 1){
                        CopyIn(groupOffset, tileOffset, this->lastTileLength);
                        Compute(this->lastTileLength);
                        CopyOut(groupOffset, tileOffset, this->lastTileLength - this->invalidLenPerResTile);
                        tileOffset += this->lastTileLength;
                    }else{
                        CopyIn(groupOffset, tileOffset, 0);
                        Compute(0);
                        CopyOut(groupOffset, tileOffset, 0);
                        tileOffset += 0;
                    }
                }

                groupOffset += this->groupLength;
            }
        }

        __aicore__ inline void CopyIn(int32_t groupOffset, int32_t tileOffset, int32_t length) {
            LocalTensor<T1> x1Local = inQueueX1.AllocTensor<T1>();

            DataCopy(x1Local[0], x1Gm[groupOffset + tileOffset], length);

            inQueueX1.EnQue(x1Local);
        }

        __aicore__ inline void Compute(int32_t length) {
            LocalTensor<T1> x1Local = inQueueX1.DeQue<T1>();
            LocalTensor<T1> yLocal = outQueueY.AllocTensor<T1>();

            Adds(this->temp1, x1Local, this->b, length);

            Adds(this->temp1, this->temp1, -(this->q), length);

            ShiftRight(this->temp2, this->temp1, 31, length);

            Muls(this->temp2, this->temp2, this->q, length);

            Sub(yLocal, this->temp1, this->temp2, length);

            inQueueX1.FreeTensor(x1Local);
            outQueueY.EnQue(yLocal);
        }

        __aicore__ inline void CopyOut(int32_t groupOffset, int32_t tileOffset, int32_t length) {
            LocalTensor<T1> yLocal = outQueueY.DeQue<T1>();

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(T1)), 0, 0, 0};
            DataCopyPad(yGm[groupOffset + tileOffset], yLocal[0], copyParams);

            outQueueY.FreeTensor(yLocal);
        }
    
    private:
        TPipe *pipe;
        TBuf<TPosition::VECCALC> buffer1, buffer2;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
        GlobalTensor<T1> x1Gm, x2Gm, x3Gm, yGm;
        LocalTensor<T1> temp1, temp2;
        int32_t b, q, groupNum, groupLength, coreLength, coreId;
        int32_t headCoreNum, tailCoreNum, headCoreGroupNum, tailCoreGroupNum;
        int32_t tileNum, tileLength, lastTileLength, invalidLength;
        int32_t resTileNum, invalidLenPerResTile;
        int64_t globalBufferIndex;
        int32_t bqIndex;
};

template <class T1>
class KernelAddModForType4 { // int32_t
    public:
        __aicore__ inline KernelAddModForType4() {}
        __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR y, TPipe* pipeIn, 
                                    int32_t groupLength, int32_t headCoreNum, int32_t tailCoreNum, 
                                    int32_t headCoreGroupNum, int32_t tailCoreGroupNum, 
                                    int32_t tileNum, int32_t tileLength, int32_t lastTileLength,
                                    int32_t invalidLength, int32_t resTileNum, int32_t invalidLenPerResTile) 
        {
            pipe = pipeIn;
            this->coreId = GetBlockIdx();
            this->globalBufferIndex = 0;
            this->coreLength = 0;
            this->groupLength = groupLength;

            this->tileNum = tileNum;
            this->tileLength = tileLength;
            this->lastTileLength = lastTileLength;
            this->invalidLength = invalidLength;
            this->resTileNum = resTileNum;
            this->invalidLenPerResTile = invalidLenPerResTile;

            if(this->coreId < headCoreNum){
                this->groupNum = headCoreGroupNum;
                this->bqIndex = this->coreId * headCoreGroupNum;
                this->coreLength = headCoreGroupNum * groupLength;
                this->globalBufferIndex = this->coreId * (headCoreGroupNum * groupLength);
            }else{
                this->groupNum = tailCoreGroupNum;
                this->bqIndex = headCoreNum * headCoreGroupNum + (this->coreId - headCoreNum) * tailCoreGroupNum;
                this->coreLength = tailCoreGroupNum * groupLength;
                this->globalBufferIndex = headCoreNum * (headCoreGroupNum * groupLength) + (this->coreId - headCoreNum) * (tailCoreGroupNum * groupLength);
            }

            this->x1Gm.SetGlobalBuffer((__gm__ T1 *)x1 + this->globalBufferIndex, this->coreLength);
            this->x2Gm.SetGlobalBuffer((__gm__ T1 *)x2 + this->globalBufferIndex, this->coreLength);
            this->x3Gm.SetGlobalBuffer((__gm__ T1 *)x3 + this->bqIndex, this->groupNum);
            this->yGm.SetGlobalBuffer((__gm__ T1 *)y + this->globalBufferIndex, this->coreLength);

            pipe->InitBuffer(inQueueX1, BUFFER_NUM, this->tileLength * sizeof(T1));
            pipe->InitBuffer(inQueueX2, BUFFER_NUM, this->tileLength * sizeof(T1));
            pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileLength * sizeof(T1));

            pipe->InitBuffer(buffer1, this->tileLength * sizeof(T1));
            pipe->InitBuffer(buffer2, this->tileLength * sizeof(T1));

            this->temp1 = buffer1.Get<T1>();
            this->temp2 = buffer2.Get<T1>();
        }

        __aicore__ inline void Process() {
            int32_t tileOffset = 0, groupOffset = 0;
            for(int32_t g = 0; g < this->groupNum; ++g){
                this->q = this->x3Gm.GetValue(g);
                tileOffset = 0;

                for(int32_t i = 0; i < this->tileNum; ++i){
                    CopyIn(groupOffset, tileOffset, this->tileLength);
                    Compute(this->tileLength);
                    CopyOut(groupOffset, tileOffset, this->tileLength);
                    tileOffset += this->tileLength;
                }

                for(uint32_t k = 0; k < BUFFER_NUM; ++k){
                    if(k < this->resTileNum - 1){
                        CopyIn(groupOffset, tileOffset, this->lastTileLength);
                        Compute(this->lastTileLength);
                        CopyOut(groupOffset, tileOffset, this->lastTileLength);
                        tileOffset += this->lastTileLength;
                    }else if(k == this->resTileNum - 1){
                        CopyIn(groupOffset, tileOffset, this->lastTileLength);
                        Compute(this->lastTileLength);
                        CopyOut(groupOffset, tileOffset, this->lastTileLength - this->invalidLenPerResTile);
                        tileOffset += this->lastTileLength;
                    }else{
                        CopyIn(groupOffset, tileOffset, 0);
                        Compute(0);
                        CopyOut(groupOffset, tileOffset, 0);
                        tileOffset += 0;
                    }
                }

                groupOffset += this->groupLength;
            }
        }

        __aicore__ inline void CopyIn(int32_t groupOffset, int32_t tileOffset, int32_t length) {
            LocalTensor<T1> x1Local = inQueueX1.AllocTensor<T1>();
            LocalTensor<T1> x2Local = inQueueX2.AllocTensor<T1>();

            DataCopy(x1Local[0], x1Gm[groupOffset + tileOffset], length);
            DataCopy(x2Local[0], x2Gm[groupOffset + tileOffset], length);

            inQueueX1.EnQue(x1Local);
            inQueueX2.EnQue(x2Local);
        }

        __aicore__ inline void Compute(int32_t length) {
            LocalTensor<T1> x1Local = inQueueX1.DeQue<T1>();
            LocalTensor<T1> x2Local = inQueueX2.DeQue<T1>();
            LocalTensor<T1> yLocal = outQueueY.AllocTensor<T1>();

            Add(this->temp1, x1Local, x2Local, length);

            Adds(this->temp1, this->temp1, -(this->q), length);

            ShiftRight(this->temp2, this->temp1, 31, length);

            Muls(this->temp2, this->temp2, this->q, length);

            Sub(yLocal, this->temp1, this->temp2, length);

            inQueueX1.FreeTensor(x1Local);
            inQueueX2.FreeTensor(x2Local);
            outQueueY.EnQue(yLocal);
        }

        __aicore__ inline void CopyOut(int32_t groupOffset, int32_t tileOffset, int32_t length) {
            LocalTensor<T1> yLocal = outQueueY.DeQue<T1>();

            DataCopyExtParams copyParams{1, static_cast<uint32_t>(length * sizeof(T1)), 0, 0, 0};
            DataCopyPad(yGm[groupOffset + tileOffset], yLocal[0], copyParams);

            outQueueY.FreeTensor(yLocal);
        }
    
    private:
        TPipe *pipe;
        TBuf<TPosition::VECCALC> buffer1, buffer2;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX1, inQueueX2;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
        GlobalTensor<T1> x1Gm, x2Gm, x3Gm, yGm;
        LocalTensor<T1> temp1, temp2;
        int32_t b, q, groupNum, groupLength, coreLength, coreId;
        int32_t headCoreNum, tailCoreNum, headCoreGroupNum, tailCoreGroupNum;
        int32_t tileNum, tileLength, lastTileLength, invalidLength;
        int32_t resTileNum, invalidLenPerResTile;
        int64_t globalBufferIndex;
        int32_t bqIndex;
};

extern "C" __global__ __aicore__ void add_mod(GM_ADDR a, GM_ADDR b, GM_ADDR q, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    if (TILING_KEY_IS(1)) { // TYPE 1
        GET_TILING_DATA_WITH_STRUCT(AddModTilingData1, tiling_data, tiling);
        TPipe pipe;
        KernelAddModForType1<int32_t> op;
        op.Init(a, b, q, y, &pipe, tiling_data.headCoreNum, tiling_data.headCoreLength, 
                tiling_data.tailCoreNum, tiling_data.tailCoreLength, tiling_data.headTileNum, 
                tiling_data.headTileLength, tiling_data.headLastTileLength, tiling_data.tailTileNum, 
                tiling_data.tailTileLength, tiling_data.tailLastTileLength, tiling_data.lastValidCoreId, 
                tiling_data.resInvalidLength, tiling_data.resTileNum);
        op.Process();
    }else if (TILING_KEY_IS(2)) { // TYPE 2
        GET_TILING_DATA_WITH_STRUCT(AddModTilingData1, tiling_data, tiling);
        TPipe pipe;
        KernelAddModForType2<int32_t> op;
        op.Init(a, b, q, y, &pipe, tiling_data.headCoreNum, tiling_data.headCoreLength, 
                tiling_data.tailCoreNum, tiling_data.tailCoreLength, tiling_data.headTileNum, 
                tiling_data.headTileLength, tiling_data.headLastTileLength, tiling_data.tailTileNum, 
                tiling_data.tailTileLength, tiling_data.tailLastTileLength, tiling_data.lastValidCoreId, 
                tiling_data.resInvalidLength, tiling_data.resTileNum);
        op.Process();
    }else if (TILING_KEY_IS(3)) { // TYPE 3
        GET_TILING_DATA_WITH_STRUCT(AddModTilingData2, tiling_data, tiling);
        TPipe pipe;
        KernelAddModForType3<int32_t> op;
        op.Init(a, b, q, y, &pipe, tiling_data.groupLength, tiling_data.headCoreNum, 
                tiling_data.tailCoreNum, tiling_data.headCoreGroupNum, tiling_data.tailCoreGroupNum, 
                tiling_data.tileNum, tiling_data.tileLength, tiling_data.lastTileLength, 
                tiling_data.invalidLength, tiling_data.resTileNum, tiling_data.invalidLenPerResTile);
        op.Process();
    }else if (TILING_KEY_IS(4)) { // TYPE 4
        GET_TILING_DATA_WITH_STRUCT(AddModTilingData2, tiling_data, tiling);
        TPipe pipe;
        KernelAddModForType4<int32_t> op;
        op.Init(a, b, q, y, &pipe, tiling_data.groupLength, tiling_data.headCoreNum, 
                tiling_data.tailCoreNum, tiling_data.headCoreGroupNum, tiling_data.tailCoreGroupNum, 
                tiling_data.tileNum, tiling_data.tileLength, tiling_data.lastTileLength, 
                tiling_data.invalidLength, tiling_data.resTileNum, tiling_data.invalidLenPerResTile);
        op.Process();
    }
}