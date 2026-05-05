
#include "montgomery_mul_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <vector>
#include <algorithm>

using namespace std;

#define ENABLE_PRINT 1

#if ENABLE_PRINT
    #define MY_PRINTF(...) printf(__VA_ARGS__)
#else
    #define MY_PRINTF(...)
#endif

namespace optiling {

static inline vector<int32_t> getTensorShape(gert::TilingContext* context, int32_t index) {
    gert::Shape s = context->GetInputTensor(index)->GetOriginShape();
    int32_t dim = s.GetDimNum();
    vector<int32_t> shape(dim);
    for (int i = 0; i < dim; ++i) shape[i] = s[i];
    return shape;
}

constexpr uint32_t BLOCK_SIZE = 32;

struct TilingArg {
    uint32_t headCoreNum;
    uint32_t headCoreLength;
    uint32_t tailCoreNum;
    uint32_t tailCoreLength;
    uint32_t headTileNum;
    uint32_t headTileLength;
    uint32_t headLastTileLength;
    uint32_t tailTileNum;
    uint32_t tailTileLength;
    uint32_t tailLastTileLength;
    uint32_t lastValidCoreId;
    uint32_t resInvalidLength;
    uint32_t resTileNum;
};

static inline TilingArg computeTilingArgs(
    uint32_t coreNum, uint32_t ubSize, uint32_t dataLength,
    uint32_t sizeofType, uint32_t BUFFER_NUM, uint32_t dataNum)
{
    uint32_t dataNumPerBlock = BLOCK_SIZE / sizeofType;
    uint32_t dataNumPerBufferBlock = dataNumPerBlock * BUFFER_NUM;

    uint32_t alignedBufDataLength =
        (dataLength + dataNumPerBufferBlock - 1) / dataNumPerBufferBlock * dataNumPerBufferBlock;

    uint32_t alignedCoDataBufBlocknum =
        (alignedBufDataLength / dataNumPerBufferBlock + coreNum - 1) / coreNum * coreNum;
    uint32_t headCoreBufBlocknum = alignedCoDataBufBlocknum / coreNum;
    uint32_t headCoreLength = headCoreBufBlocknum * dataNumPerBufferBlock;
    uint32_t tailCoreBufBlocknum = (headCoreBufBlocknum == 0) ? 0 : (headCoreBufBlocknum - 1);
    uint32_t tailCoreLength = tailCoreBufBlocknum * dataNumPerBufferBlock;
    uint32_t tailCoreNum = (alignedCoDataBufBlocknum > 0)
                               ? (alignedCoDataBufBlocknum -
                                  static_cast<uint32_t>(alignedBufDataLength / dataNumPerBufferBlock))
                               : 0;
    uint32_t headCoreNum = coreNum - tailCoreNum;

    uint32_t avaiBlockNumPerCore = ubSize / dataNum / BLOCK_SIZE / BUFFER_NUM;

    uint32_t repeatBytes = 512;
    uint32_t blockNumPerRepeat = repeatBytes / sizeofType / dataNumPerBlock;
    if (blockNumPerRepeat > 0) {
        avaiBlockNumPerCore = (avaiBlockNumPerCore / blockNumPerRepeat) * blockNumPerRepeat;
    }
    if (avaiBlockNumPerCore == 0) {
        avaiBlockNumPerCore = (blockNumPerRepeat > 0) ? blockNumPerRepeat : 1;
    }

    uint32_t tempDataBlockNum = headCoreBufBlocknum * BUFFER_NUM;
    uint32_t headTileNum = tempDataBlockNum / avaiBlockNumPerCore / BUFFER_NUM * BUFFER_NUM;
    uint32_t headTileLength = avaiBlockNumPerCore * dataNumPerBlock;
    uint32_t headLastTileLength = (headCoreLength - headTileNum * headTileLength) / BUFFER_NUM;
    if (headLastTileLength == 0 && headTileNum > 0) {
        headLastTileLength = headTileLength;
        headTileNum -= BUFFER_NUM;
    }

    tempDataBlockNum = tailCoreBufBlocknum * BUFFER_NUM;
    uint32_t tailTileNum = tempDataBlockNum / avaiBlockNumPerCore / BUFFER_NUM * BUFFER_NUM;
    uint32_t tailTileLength = avaiBlockNumPerCore * dataNumPerBlock;
    uint32_t tailLastTileLength = (tailCoreLength - tailTileNum * tailTileLength) / BUFFER_NUM;
    if (tailLastTileLength == 0 && tailTileNum > 0) {
        tailLastTileLength = tailTileLength;
        tailTileNum -= BUFFER_NUM;
    }

    uint32_t lastValidCoreId = 0;
    if (tailCoreBufBlocknum == 0) {
        lastValidCoreId = headCoreNum - 1;
    } else {
        lastValidCoreId = coreNum - 1;
    }

    uint32_t resInvalidLength =
        headCoreNum * (headTileNum * headTileLength + headLastTileLength * BUFFER_NUM) +
        tailCoreNum * (tailTileNum * tailTileLength + tailLastTileLength * BUFFER_NUM) -
        dataLength;
    uint32_t lastTileLength = (lastValidCoreId + 1) <= headCoreNum ? headLastTileLength : tailLastTileLength;
    uint32_t resTileNum = (lastTileLength > 0) ? (BUFFER_NUM - static_cast<uint32_t>(resInvalidLength / lastTileLength))
                                               : 0;

    return TilingArg{headCoreNum, headCoreLength, tailCoreNum, tailCoreLength,
                     headTileNum, headTileLength, headLastTileLength,
                     tailTileNum, tailTileLength, tailLastTileLength,
                     lastValidCoreId, resInvalidLength, resTileNum};
}

static ge::graphStatus TilingFunc(gert::TilingContext* context) {
    uint64_t ub_size = 0;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
    uint32_t aivNum = platform.GetCoreNumAiv();
    MY_PRINTF("ub_size=%lu, aivNum=%u\n", (unsigned long)ub_size, aivNum);

    auto dt = context->GetInputTensor(0)->GetDataType();
    if (dt != ge::DT_INT32) {
        context->SetTilingKey(2);
        return ge::GRAPH_SUCCESS;
    }
    context->SetTilingKey(1);

    auto xShape = getTensorShape(context, 0);
    auto yShape = getTensorShape(context, 1);
    auto muShape = getTensorShape(context, 2);
    auto qShape  = getTensorShape(context, 3);

    if (xShape.size() != 2 || yShape.size() != 2) return ge::GRAPH_FAILED;
    uint32_t L = static_cast<uint32_t>(xShape[0]);
    uint32_t N = static_cast<uint32_t>(xShape[1]);
    if (yShape[0] != (int32_t)L || yShape[1] != (int32_t)N) return ge::GRAPH_FAILED;
    if (muShape.size() != 1 || qShape.size() != 1) return ge::GRAPH_FAILED;
    if ((uint32_t)muShape[0] != L || (uint32_t)qShape[0] != L) return ge::GRAPH_FAILED;

    uint32_t totalLength = L * N;
    uint32_t blockDim = aivNum;
    context->SetBlockDim(blockDim);

    uint32_t BUFFER_NUM = 2;
    ub_size -= 8192;

    uint32_t sizeofType = 4;
    // Reuse the output local tensor as the long-lived T_hi scratch, so the
    // default operator only needs 7 dedicated temp buffers instead of 8.
    uint32_t dataNum = 9;

    TilingArg args = computeTilingArgs(blockDim, static_cast<uint32_t>(ub_size), totalLength, sizeofType, BUFFER_NUM, dataNum);

    MontgomeryMulTilingData tiling;
    tiling.set_L(L);
    tiling.set_N(N);
    tiling.set_headCoreNum(args.headCoreNum);
    tiling.set_headCoreLength(args.headCoreLength);
    tiling.set_tailCoreNum(args.tailCoreNum);
    tiling.set_tailCoreLength(args.tailCoreLength);
    tiling.set_headTileNum(args.headTileNum);
    tiling.set_headTileLength(args.headTileLength);
    tiling.set_headLastTileLength(args.headLastTileLength);
    tiling.set_tailTileNum(args.tailTileNum);
    tiling.set_tailTileLength(args.tailTileLength);
    tiling.set_tailLastTileLength(args.tailLastTileLength);
    tiling.set_lastValidCoreId(args.lastValidCoreId);
    tiling.set_resInvalidLength(args.resInvalidLength);
    tiling.set_resTileNum(args.resTileNum);

    MY_PRINTF("L=%u N=%u blockDim=%u headCoreNum=%u headCoreLength=%u tailCoreNum=%u tailCoreLength=%u\n",
              L, N, blockDim, args.headCoreNum, args.headCoreLength, args.tailCoreNum, args.tailCoreLength);
    MY_PRINTF("headTileNum=%u headTileLength=%u headLastTileLength=%u tailTileNum=%u tailTileLength=%u tailLastTileLength=%u\n",
              args.headTileNum, args.headTileLength, args.headLastTileLength,
              args.tailTileNum, args.tailTileLength, args.tailLastTileLength);
    MY_PRINTF("lastValidCoreId=%u resInvalidLength=%u resTileNum=%u\n",
              args.lastValidCoreId, args.resInvalidLength, args.resTileNum);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(),
                        context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context) {
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* z_shape = context->GetOutputShape(0);
    *z_shape = *x_shape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
    auto dt = context->GetInputDataType(0);
    context->SetOutputDataType(0, dt);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {

class MontgomeryMul : public OpDef {
public:
    explicit MontgomeryMul(const char* name) : OpDef(name) {
        this->Input("x").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q_mu").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("z").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        // this->Attr("r_bits").Int(); // optional

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(MontgomeryMul);

} // namespace ops
