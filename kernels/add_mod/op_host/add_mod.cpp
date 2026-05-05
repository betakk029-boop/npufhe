#include <vector>
#include <algorithm>
#include "add_mod_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <iomanip> 
#define ENABLE_PRINT 1 // 改成 0 就可以禁止打印

#if ENABLE_PRINT
    #define MY_PRINTF(...) printf(__VA_ARGS__)
    #define PRINTG_SHAPE(...) printShape(__VA_ARGS__)
#else
    #define MY_PRINTF(...) // 空宏
    #define PRINTG_SHAPE(...)
#endif

using namespace std;

static void printShape(vector<int32_t> &x_shape) {
    for (int i = 0; i < x_shape.size(); ++i) {
        printf("%d ", x_shape[i]);
    }
    printf("\n");
}


static void PrintOneMem(const char* name, uint64_t bytes)
{
    const double kib = static_cast<double>(bytes) / 1024.0;
    const double mib = static_cast<double>(bytes) / (1024.0 * 1024.0);

    std::cout << "[Ascend] " << std::left << std::setw(7) << name << ": "
              << bytes << " bytes ("
              << std::fixed << std::setprecision(2)
              << kib << " KiB, " << mib << " MiB)\n";
}
static void PrintAllCoreMemSizes(platform_ascendc::PlatformAscendC& ascendcPlatform)
{
    struct Item {
        const char* name;
        platform_ascendc::CoreMemType type;
    };

    const Item items[] = {
        {"L0_A", platform_ascendc::CoreMemType::L0_A},
        {"L0_B", platform_ascendc::CoreMemType::L0_B},
        {"L0_C", platform_ascendc::CoreMemType::L0_C},
        {"L1",   platform_ascendc::CoreMemType::L1},
        {"L2",   platform_ascendc::CoreMemType::L2},
        {"UB",   platform_ascendc::CoreMemType::UB},
        {"HBM",  platform_ascendc::CoreMemType::HBM},
    };

    for (const auto& it : items) {
        uint64_t bytes = 0;
        ascendcPlatform.GetCoreMemSize(it.type, bytes);

        // 有些平台/产品可能对部分类型返回 0（不支持或不可见）
        PrintOneMem(it.name, bytes);
    }
}


namespace optiling {

    // 获取第 index 个 tensor 的 shape
    static vector<int32_t> getTensorShape(gert::TilingContext* context, int32_t index){
        gert::Shape originShape = context->GetInputTensor(index)->GetOriginShape();
        int32_t dimNum = originShape.GetDimNum();
        vector<int32_t> shape(dimNum);
        for(int32_t i = 0; i < dimNum; ++i){
            shape[i] = originShape[i];
        }

        return shape;
    }

    const uint32_t BLOCK_SIZE = 32;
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

    static TilingArg computeTilingArgs(uint32_t coreNum, uint32_t ubSize, uint32_t dataLength, uint32_t sizeOfDataType, uint32_t BUFFER_NUM, uint32_t dataNum){
        // 1. 先把数据对齐到 32B * BUFFER_NUM
        uint32_t dataNumPerBlock = BLOCK_SIZE / sizeOfDataType;
        uint32_t dataNumPerBufferBlock = dataNumPerBlock * BUFFER_NUM;
        uint32_t alignedBufDataLength = (dataLength + dataNumPerBufferBlock - 1) / dataNumPerBufferBlock * dataNumPerBufferBlock;
        // 2. 把数据对齐到 coreNum 个 buffer_block
        uint32_t alignedCoDataBufBlocknum = (alignedBufDataLength / dataNumPerBufferBlock + coreNum - 1) / coreNum * coreNum;
        // 3. 把对齐数据分给每个核(核间切分)
        uint32_t headCoreBufBlocknum = alignedCoDataBufBlocknum / coreNum;
        uint32_t headCoreLength = headCoreBufBlocknum * dataNumPerBufferBlock;
        uint32_t tailCoreBufBlocknum = headCoreBufBlocknum - 1;
        uint32_t tailCoreLength = tailCoreBufBlocknum * dataNumPerBufferBlock;
        uint32_t tailCoreNum = alignedCoDataBufBlocknum - int(alignedBufDataLength / dataNumPerBufferBlock);
        uint32_t headCoreNum = coreNum - tailCoreNum;
        // 4. 计算一个 core 的 ub 能容纳一个输入的单 BUFFER 的多少个 block（核内切分）
        uint32_t avaiBlockNumPerCore = ubSize / dataNum / BLOCK_SIZE / BUFFER_NUM;
        // 由于要使用CompareScalar函数，保证256字节对齐，为了 512字节对齐搬运效果最佳
        uint32_t repeatBytes = 512;
        uint32_t blockNumPerRepeat = repeatBytes / sizeOfDataType / dataNumPerBlock;
        avaiBlockNumPerCore = avaiBlockNumPerCore / blockNumPerRepeat * blockNumPerRepeat;

        // 分别计算头部核和尾部核的 tiling 参数
        uint32_t tempDataBlockNum = 0;
        tempDataBlockNum = headCoreBufBlocknum * BUFFER_NUM;
        uint32_t headTileNum = tempDataBlockNum / avaiBlockNumPerCore / BUFFER_NUM * BUFFER_NUM;
        uint32_t headTileLength = avaiBlockNumPerCore * dataNumPerBlock;
        uint32_t headLastTileLength = (headCoreLength - headTileNum * headTileLength) / BUFFER_NUM;
        if(headLastTileLength == 0 && headTileNum > 0){
            headLastTileLength = headTileLength;
            headTileNum = headTileNum - BUFFER_NUM;
        }
        
        tempDataBlockNum = tailCoreBufBlocknum * BUFFER_NUM;
        uint32_t tailTileNum = tempDataBlockNum / avaiBlockNumPerCore / BUFFER_NUM * BUFFER_NUM;
        uint32_t tailTileLength = avaiBlockNumPerCore * dataNumPerBlock;
        uint32_t tailLastTileLength = (tailCoreLength - tailTileNum * tailTileLength) / BUFFER_NUM;
        if(tailLastTileLength == 0 && tailTileNum > 0){
            tailLastTileLength = tailTileLength;
            tailTileNum = tailTileNum - BUFFER_NUM;
        }
                    
        // 含有对齐多余数0据的核ID
        uint32_t lastValidCoreId = 0;
        if(tailCoreBufBlocknum == 0){
            lastValidCoreId = headCoreNum - 1;
        }else{
            lastValidCoreId = coreNum - 1;
        }
            
        // 多余不需要计算的数的数量
        uint32_t resInvalidLength = headCoreNum * (headTileNum * headTileLength + headLastTileLength * BUFFER_NUM) + tailCoreNum * (tailTileNum * tailTileLength + tailLastTileLength * BUFFER_NUM) - dataLength;
        uint32_t lastTileLength = 0;
        if((lastValidCoreId + 1) <= headCoreNum){
            lastTileLength = headLastTileLength;
        }else{
            lastTileLength = tailLastTileLength;
        }
        // 尾部需要计算的数据占用的尾部 tile 的数量
        uint32_t resTileNum = BUFFER_NUM - int(resInvalidLength / lastTileLength);
        TilingArg tilingArgs = {headCoreNum, headCoreLength, tailCoreNum, tailCoreLength, headTileNum, headTileLength, headLastTileLength, tailTileNum, tailTileLength, tailLastTileLength, lastValidCoreId, resInvalidLength, resTileNum};

        return tilingArgs;
    }

    struct SingleTilingArg {
        uint32_t tileNum;
        uint32_t tileLength;
        uint32_t lastTileLength;
        uint32_t invalidLength;
        uint32_t resTileNum;
        uint32_t invalidLenPerResTile;
    };

    SingleTilingArg computeSingleTilingArgs(uint32_t ubSize, uint32_t totalLength, uint32_t sizeOfDataType, uint32_t BUFFER_NUM, uint32_t dataNum){
        uint32_t blockDataNum = BLOCK_SIZE / sizeOfDataType;
        uint32_t bufferBlockDataNum = blockDataNum * BUFFER_NUM;
        uint32_t tatalLengthAligned = (totalLength + bufferBlockDataNum - 1) / bufferBlockDataNum * bufferBlockDataNum;
        uint32_t max_tile_block_num = ubSize / dataNum / BUFFER_NUM / BLOCK_SIZE;
        uint32_t tile_block_num = max_tile_block_num / BUFFER_NUM * BUFFER_NUM;
        uint32_t alignedDataBlockNum = tatalLengthAligned / blockDataNum;
        SingleTilingArg arg;
        arg.tileNum = alignedDataBlockNum / tile_block_num;
        arg.tileNum = arg.tileNum / BUFFER_NUM * BUFFER_NUM;
        arg.tileLength = tile_block_num * blockDataNum;
        arg.lastTileLength = (tatalLengthAligned - arg.tileNum * arg.tileLength) / BUFFER_NUM;
        if(arg.lastTileLength == 0){
            arg.lastTileLength = arg.tileLength;
            arg.tileNum = arg.tileNum - BUFFER_NUM;
        }
        arg.invalidLength = arg.tileNum * arg.tileLength + arg.lastTileLength * BUFFER_NUM - totalLength;
        arg.resTileNum = BUFFER_NUM - arg.invalidLength / arg.lastTileLength;
        arg.invalidLenPerResTile = arg.tileNum * arg.tileLength + arg.lastTileLength * arg.resTileNum - totalLength;

        return arg;
    }

    static ge::graphStatus TilingFunc(gert::TilingContext* context) {

        // 1. 获取平台信息
        uint64_t ub_size;
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        auto socVersion = ascendcPlatform.GetSocVersion();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_size);
        uint32_t aivNum = ascendcPlatform.GetCoreNumAiv(); // vector core num  1
        MY_PRINTF("ub_size = %d, aivNum = %d\n", ub_size, aivNum);

        // 获取l2_cache信息
        PrintAllCoreMemSizes(ascendcPlatform);


        // 2. 获取数据信息
        uint32_t x1TotalLength = context->GetInputTensor(0)->GetShapeSize(); // a
        uint32_t x2TotalLength = context->GetInputTensor(1)->GetShapeSize(); // b
        uint32_t x3TotalLength = context->GetInputTensor(2)->GetShapeSize(); // q
        auto dt = context->GetInputTensor(0)->GetDataType();

        // 获取 shape 信息
        vector<int32_t> x1Shape = getTensorShape(context, 0);
        vector<int32_t> x2Shape = getTensorShape(context, 1);
        vector<int32_t> x3Shape = getTensorShape(context, 2);
        MY_PRINTF("x1Shape: ");
        PRINTG_SHAPE(x1Shape);
        MY_PRINTF("x2Shape: ");
        PRINTG_SHAPE(x2Shape);
        MY_PRINTF("x3Shape: ");
        PRINTG_SHAPE(x3Shape);

        // 分 shape 处理算子
        if(x1Shape.size() == 1 && x2Shape.size() == 1 && x3Shape.size() == 1){
            // 1. 第一种情况 ([N] + [1]) % [1] = [N]
            if(x2Shape[0] == 1 && x3Shape[0] == 1){
                MY_PRINTF("----------------[TYPE 1]----------------\n");
                context->SetTilingKey(1);

                uint32_t sizeOfDataType = 4;
                uint32_t data_num = 3, BUFFER_NUM = 2;
                TilingArg args = computeTilingArgs(aivNum, ub_size, x1TotalLength, sizeOfDataType, BUFFER_NUM, data_num);

                MY_PRINTF("headCoreNum = %d, headCoreLength = %d, tailCoreNum = %d, tailCoreLength = %d, headTileNum = %d, headTileLength = %d, headLastTileLength = %d, tailTileNum = %d, tailTileLength = %d, tailLastTileLength = %d, lastValidCoreId = %d, resInvalidLength = %d, resTileNum = %d\n", args.headCoreNum, args.headCoreLength, args.tailCoreNum, args.tailCoreLength, args.headTileNum, args.headTileLength, args.headLastTileLength, args.tailTileNum, args.tailTileLength, args.tailLastTileLength, args.lastValidCoreId, args.resInvalidLength, args.resTileNum);

                AddModTilingData1 tiling;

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

                context->SetBlockDim(aivNum);
                tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
                context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            }
            // 2. 第二种情况 ([N] + [N]) % [1] = [N]
            else if(x1Shape[0] == x2Shape[0] && x3Shape[0] == 1){
                MY_PRINTF("----------------[TYPE 2]----------------\n");
                context->SetTilingKey(2);

                uint32_t sizeOfDataType = 4;
                uint32_t data_num = 4, BUFFER_NUM = 2;
                TilingArg args = computeTilingArgs(aivNum, ub_size, x1TotalLength, sizeOfDataType, BUFFER_NUM, data_num);

                MY_PRINTF("headCoreNum = %d, headCoreLength = %d, tailCoreNum = %d, tailCoreLength = %d, headTileNum = %d, headTileLength = %d, headLastTileLength = %d, tailTileNum = %d, tailTileLength = %d, tailLastTileLength = %d, lastValidCoreId = %d, resInvalidLength = %d, resTileNum = %d\n", args.headCoreNum, args.headCoreLength, args.tailCoreNum, args.tailCoreLength, args.headTileNum, args.headTileLength, args.headLastTileLength, args.tailTileNum, args.tailTileLength, args.tailLastTileLength, args.lastValidCoreId, args.resInvalidLength, args.resTileNum);

                AddModTilingData1 tiling;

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

                context->SetBlockDim(aivNum);
                tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
                context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            }
            // 非法情况
            else{
                MY_PRINTF("[UNKNOWN!]\n");
                AddModTilingData1 tiling;
                context->SetBlockDim(1);
                tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
                context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            }
        }else if(x1Shape.size() == 2 && x2Shape.size() == 2 && x3Shape.size() == 2){
            // 3. 第三种情况 ([N, N1] + [N, 1]) % [N, 1] = [N, N1]
            if(x2Shape[1] == 1 && x3Shape[1] == 1){
                MY_PRINTF("----------------[TYPE 3]----------------\n");
                context->SetTilingKey(3);

                uint32_t sizeOfDataType = 4;
                uint32_t bufferNum = 2, dataNum = 3;
                
                int32_t groupNum = x1Shape[0];
                int32_t groupLength = x1Shape[1];

                SingleTilingArg tilingArgs = computeSingleTilingArgs(ub_size, groupLength, sizeOfDataType, bufferNum, dataNum);

                uint32_t headCoreGroupNum = (groupNum + aivNum - 1) / aivNum;
                uint32_t tailCoreGroupNum = headCoreGroupNum - 1;
                uint32_t tailCoreNum = headCoreGroupNum * aivNum - groupNum;
                uint32_t headCoreNum = aivNum - tailCoreNum;

                MY_PRINTF("groupNum: %d\n", groupNum);
                MY_PRINTF("groupLength: %d\n", groupLength);
                MY_PRINTF("headCoreNum: %d\n", headCoreNum);
                MY_PRINTF("tailCoreNum: %d\n", tailCoreNum);
                MY_PRINTF("headCoreGroupNum: %d\n", headCoreGroupNum);
                MY_PRINTF("tailCoreGroupNum: %d\n", tailCoreGroupNum);
                MY_PRINTF("tileNum: %d\n", tilingArgs.tileNum);
                MY_PRINTF("tileLength: %d\n", tilingArgs.tileLength);
                MY_PRINTF("lastTileLength: %d\n", tilingArgs.lastTileLength);
                MY_PRINTF("invalidLength: %d\n", tilingArgs.invalidLength);
                MY_PRINTF("resTileNum: %d\n", tilingArgs.resTileNum);
                MY_PRINTF("invalidLenPerResTile: %d\n", tilingArgs.invalidLenPerResTile);

                AddModTilingData2 tiling;

                tiling.set_groupNum(groupNum);
                tiling.set_groupLength(groupLength);
                tiling.set_headCoreNum(headCoreNum);
                tiling.set_headCoreGroupNum(headCoreGroupNum);
                tiling.set_tailCoreNum(tailCoreNum);
                tiling.set_tailCoreGroupNum(tailCoreGroupNum);

                tiling.set_tileNum(tilingArgs.tileNum);
                tiling.set_tileLength(tilingArgs.tileLength);
                tiling.set_lastTileLength(tilingArgs.lastTileLength);
                tiling.set_invalidLength(tilingArgs.invalidLength);
                tiling.set_resTileNum(tilingArgs.resTileNum);
                tiling.set_invalidLenPerResTile(tilingArgs.invalidLenPerResTile);

                context->SetBlockDim(aivNum);
                tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
                context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            }
            // 4. 第四种情况 ([N, N1] + [N, N1]) % [N, 1] = [N, N1]
            else if(x1Shape[1] == x2Shape[1] && x3Shape[1] == 1){
                MY_PRINTF("----------------[TYPE 4]----------------\n");
                context->SetTilingKey(4);

                uint32_t sizeOfDataType = 4;
                uint32_t bufferNum = 2, dataNum = 4;
                
                int32_t groupNum = x1Shape[0];
                int32_t groupLength = x1Shape[1];

                SingleTilingArg tilingArgs = computeSingleTilingArgs(ub_size, groupLength, sizeOfDataType, bufferNum, dataNum);

                uint32_t headCoreGroupNum = (groupNum + aivNum - 1) / aivNum;
                uint32_t tailCoreGroupNum = headCoreGroupNum - 1;
                uint32_t tailCoreNum = headCoreGroupNum * aivNum - groupNum;
                uint32_t headCoreNum = aivNum - tailCoreNum;

                MY_PRINTF("groupNum: %d\n", groupNum);
                MY_PRINTF("groupLength: %d\n", groupLength);
                MY_PRINTF("headCoreNum: %d\n", headCoreNum);
                MY_PRINTF("tailCoreNum: %d\n", tailCoreNum);
                MY_PRINTF("headCoreGroupNum: %d\n", headCoreGroupNum);
                MY_PRINTF("tailCoreGroupNum: %d\n", tailCoreGroupNum);
                MY_PRINTF("tileNum: %d\n", tilingArgs.tileNum);
                MY_PRINTF("tileLength: %d\n", tilingArgs.tileLength);
                MY_PRINTF("lastTileLength: %d\n", tilingArgs.lastTileLength);
                MY_PRINTF("invalidLength: %d\n", tilingArgs.invalidLength);
                MY_PRINTF("resTileNum: %d\n", tilingArgs.resTileNum);
                MY_PRINTF("invalidLenPerResTile: %d\n", tilingArgs.invalidLenPerResTile);

                AddModTilingData2 tiling;

                tiling.set_groupNum(groupNum);
                tiling.set_groupLength(groupLength);
                tiling.set_headCoreNum(headCoreNum);
                tiling.set_headCoreGroupNum(headCoreGroupNum);
                tiling.set_tailCoreNum(tailCoreNum);
                tiling.set_tailCoreGroupNum(tailCoreGroupNum);

                tiling.set_tileNum(tilingArgs.tileNum);
                tiling.set_tileLength(tilingArgs.tileLength);
                tiling.set_lastTileLength(tilingArgs.lastTileLength);
                tiling.set_invalidLength(tilingArgs.invalidLength);
                tiling.set_resTileNum(tilingArgs.resTileNum);
                tiling.set_invalidLenPerResTile(tilingArgs.invalidLenPerResTile);

                context->SetBlockDim(aivNum);
                tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
                context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            }
            // 非法情况
            else{
                MY_PRINTF("[UNKNOWN!]\n");
                AddModTilingData1 tiling;
                context->SetBlockDim(1);
                tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
                context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
            }
        }
        // 非法情况
        else{
            MY_PRINTF("[UNKNOWN!]\n");
            AddModTilingData1 tiling;
            context->SetBlockDim(1);
            tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
            context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
        }

        return ge::GRAPH_SUCCESS;
    }
}


namespace ge {
    static ge::graphStatus InferShape(gert::InferShapeContext* context) {
        const gert::Shape* x1_shape = context->GetInputShape(0);
        gert::Shape* y_shape = context->GetOutputShape(0);
        *y_shape = *x1_shape;
        return GRAPH_SUCCESS;
    }

    static ge::graphStatus InferDataType(gert::InferDataTypeContext *context) {
        const auto inputDataType = context->GetInputDataType(0);
        context->SetOutputDataType(0, inputDataType);
        return ge::GRAPH_SUCCESS;
    }
}


namespace ops {
    class AddMod : public OpDef {
    public:
        explicit AddMod(const char* name) : OpDef(name)
        {
            this->Input("a")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
            this->Input("b")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
            this->Input("q")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
            this->Output("y")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});

            this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

            this->AICore()
                .SetTiling(optiling::TilingFunc);
            this->AICore().AddConfig("ascend910b");

        }
    };

    OP_ADD(AddMod);
}
