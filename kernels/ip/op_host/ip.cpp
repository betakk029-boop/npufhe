#include "ip_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
constexpr uint32_t kReservedUbBytes = 8192;
constexpr uint32_t kBytesPerRepeat = 256;
constexpr uint32_t kElemSize = sizeof(int32_t);
constexpr uint32_t kLaneAlignElems = kBytesPerRepeat / kElemSize;
constexpr uint32_t kQueueBudgetElems = 6;
constexpr uint32_t kPersistentBudgetElems = 1;
constexpr uint32_t kScratchBudgetElems = 8;
constexpr uint32_t kPerElemBufferBudget =
    (kQueueBudgetElems + kPersistentBudgetElems + kScratchBudgetElems) * kElemSize;  // matches 3 input queues + 1 persistent buffer + 8 scratch buffers in kernel InitBuffer

static inline uint32_t AlignDown(uint32_t value, uint32_t align)
{
    return align == 0 ? value : (value / align) * align;
}

static inline std::vector<int32_t> GetTensorShape(gert::TilingContext* context, size_t index)
{
    gert::Shape shape = context->GetInputTensor(index)->GetOriginShape();
    std::vector<int32_t> dims(shape.GetDimNum());
    for (int32_t i = 0; i < shape.GetDimNum(); ++i) {
        dims[i] = static_cast<int32_t>(shape[i]);
    }
    return dims;
}

static inline bool ReadListIntAttr(gert::TilingContext* context, size_t index, std::vector<int32_t>& out)
{
    if (context->GetAttrs() == nullptr) {
        return false;
    }
    const auto* attr = context->GetAttrs()->GetListInt(index);
    if (attr == nullptr) {
        return false;
    }
    out.resize(attr->GetSize());
    const int64_t* data = attr->GetData();
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<int32_t>(data[i]);
    }
    return true;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context->GetInputTensor(0)->GetDataType() != ge::DT_INT32 ||
        context->GetInputTensor(1)->GetDataType() != ge::DT_INT32 ||
        context->GetInputTensor(2)->GetDataType() != ge::DT_INT32) {
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(1);

    const std::vector<int32_t> xShape = GetTensorShape(context, 0);
    const std::vector<int32_t> keyShape = GetTensorShape(context, 1);
    const std::vector<int32_t> keyShoupShape = GetTensorShape(context, 2);
    if (xShape.size() != 3 || keyShape != xShape || keyShoupShape != xShape) {
        return ge::GRAPH_FAILED;
    }

    int32_t numRns = 0;
    int32_t dDim = 0;
    int32_t polyDegree = 0;
    if (context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (const int64_t* numRnsAttr = context->GetAttrs()->GetInt(0)) {
        numRns = static_cast<int32_t>(*numRnsAttr);
    }
    if (const int64_t* dAttr = context->GetAttrs()->GetInt(1)) {
        dDim = static_cast<int32_t>(*dAttr);
    }
    if (const int64_t* nAttr = context->GetAttrs()->GetInt(2)) {
        polyDegree = static_cast<int32_t>(*nAttr);
    }

    std::vector<int32_t> qArray;
    if (!ReadListIntAttr(context, 3, qArray)) {
        return ge::GRAPH_FAILED;
    }

    if (numRns <= 0 || dDim <= 0 || polyDegree <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (numRns > static_cast<int32_t>(IP_MAX_RNS)) {
        return ge::GRAPH_FAILED;
    }
    if (xShape[0] != numRns || xShape[1] != dDim || xShape[2] != polyDegree) {
        return ge::GRAPH_FAILED;
    }
    if (static_cast<int32_t>(qArray.size()) != numRns) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < numRns; ++i) {
        if (qArray[i] <= 1 || qArray[i] > 0x7FFFFFFF) {
            return ge::GRAPH_FAILED;
        }
    }

    uint64_t ubSize = 0;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t aivNum = platform.GetCoreNumAiv();
    if (aivNum == 0) {
        aivNum = 1;
    }

    const uint32_t availableUb = static_cast<uint32_t>(ubSize > kReservedUbBytes ? ubSize - kReservedUbBytes : ubSize);
    uint32_t tileLength = availableUb / kPerElemBufferBudget;
    tileLength = std::max<uint32_t>(kLaneAlignElems, AlignDown(tileLength, kLaneAlignElems));
    tileLength = std::min<uint32_t>(tileLength, static_cast<uint32_t>(polyDegree));
    if (tileLength == 0) {
        tileLength = std::min<uint32_t>(kLaneAlignElems, static_cast<uint32_t>(polyDegree));
    }

    const uint32_t blockDim = std::min<uint32_t>(static_cast<uint32_t>(numRns), aivNum);

    IPTilingData tiling;
    tiling.set_numRNS(static_cast<uint32_t>(numRns));
    tiling.set_D(static_cast<uint32_t>(dDim));
    tiling.set_N(static_cast<uint32_t>(polyDegree));
    tiling.set_blockDim(blockDim);
    tiling.set_tileLength(tileLength);
    tiling.set_qArray(qArray.data());

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling


namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* x1_shape = context->GetInputShape(0);
    if (x1_shape->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    gert::Shape* y_shape = context->GetOutputShape(0);
    y_shape->SetDimNum(2);
    (*y_shape)[0] = (*x1_shape)[0];
    (*y_shape)[1] = (*x1_shape)[2];
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge


namespace ops {
class IP : public OpDef {
public:
    explicit IP(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("key_shoup")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("num_rns").AttrType(REQUIRED).Int();
        this->Attr("d").AttrType(REQUIRED).Int();
        this->Attr("poly_degree").AttrType(REQUIRED).Int();
        this->Attr("q_array").AttrType(REQUIRED).ListInt();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(IP);
}  // namespace ops
