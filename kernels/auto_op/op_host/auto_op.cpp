#include "auto_op_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace {
constexpr uint32_t kReservedUbBytes = 8192;
constexpr uint32_t kBlockSizeBytes = 32;
constexpr uint32_t kOutputElemBytes = sizeof(int32_t);
constexpr uint32_t kOffsetElemBytes = sizeof(uint32_t);
constexpr uint32_t kTmpElemBytes = sizeof(int32_t);
constexpr uint32_t kBufferNum = 2;
constexpr uint32_t kTileAlignElems = 64;
constexpr uint32_t kPrefixAlignElems = kBlockSizeBytes / kOutputElemBytes;
constexpr uint32_t kVecRepeatElems = 256 / kOutputElemBytes;
constexpr uint32_t kReversePerElemUbBudget =
    kBufferNum * kOutputElemBytes +
    kBufferNum * kOutputElemBytes +
    kOffsetElemBytes +
    kOffsetElemBytes +
    kTmpElemBytes +
    sizeof(uint32_t);
constexpr uint32_t kReverseFixedUbBytes =
    kBufferNum * kVecRepeatElems * kOutputElemBytes;

static inline std::vector<int32_t> GetTensorShape(gert::TilingContext* context, size_t index)
{
    const gert::StorageShape* inputShape = context->GetInputShape(index);
    if (inputShape == nullptr) {
        return {};
    }
    const gert::Shape& shape = inputShape->GetStorageShape();
    std::vector<int32_t> dims(shape.GetDimNum());
    for (int32_t i = 0; i < shape.GetDimNum(); ++i) {
        dims[i] = static_cast<int32_t>(shape.GetDim(i));
    }
    return dims;
}

static inline int64_t Numel(const std::vector<int32_t>& dims)
{
    int64_t numel = 1;
    for (int32_t dim : dims) {
        if (dim <= 0) {
            return 0;
        }
        numel *= static_cast<int64_t>(dim);
    }
    return numel;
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

static inline uint32_t AlignDown(uint32_t value, uint32_t align)
{
    return align == 0 ? value : (value / align) * align;
}
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context->GetInputTensor(0)->GetDataType() != ge::DT_INT32 ||
        context->GetInputTensor(1)->GetDataType() != ge::DT_INT32 ||
        context->GetInputTensor(2)->GetDataType() != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }

    const std::vector<int32_t> xShape = GetTensorShape(context, 0);
    const std::vector<int32_t> offsetShape = GetTensorShape(context, 1);
    const std::vector<int32_t> signShape = GetTensorShape(context, 2);
    if (xShape.size() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (Numel(offsetShape) != xShape[1] || Numel(signShape) != xShape[1]) {
        return ge::GRAPH_FAILED;
    }

    if (context->GetAttrs() == nullptr) {
        return ge::GRAPH_FAILED;
    }

    int32_t numRns = 0;
    int32_t polyDegree = 0;
    int32_t k = 0;
    if (const int64_t* numRnsAttr = context->GetAttrs()->GetInt(0)) {
        numRns = static_cast<int32_t>(*numRnsAttr);
    }
    if (const int64_t* polyDegreeAttr = context->GetAttrs()->GetInt(1)) {
        polyDegree = static_cast<int32_t>(*polyDegreeAttr);
    }
    if (const int64_t* kAttr = context->GetAttrs()->GetInt(2)) {
        k = static_cast<int32_t>(*kAttr);
    }

    std::vector<int32_t> qArray;
    if (!ReadListIntAttr(context, 3, qArray)) {
        return ge::GRAPH_FAILED;
    }

    if (numRns <= 0 || polyDegree <= 0 || numRns > static_cast<int32_t>(AUTO_OP_MAX_RNS)) {
        return ge::GRAPH_FAILED;
    }
    if (xShape[0] != numRns || xShape[1] != polyDegree) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t xTotalLength = context->GetInputTensor(0)->GetShapeSize();
    const uint32_t offsetTotalLength = context->GetInputTensor(1)->GetShapeSize();
    const uint32_t signTotalLength = context->GetInputTensor(2)->GetShapeSize();
    if (xTotalLength != static_cast<uint32_t>(numRns * polyDegree) ||
        offsetTotalLength != static_cast<uint32_t>(polyDegree) ||
        signTotalLength != static_cast<uint32_t>(polyDegree)) {
        return ge::GRAPH_FAILED;
    }

    if (qArray.empty() || static_cast<int32_t>(qArray.size()) < numRns) {
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < numRns; ++i) {
        const int32_t q = qArray[i];
        if (q <= 0 || q > 0x7FFFFFFF) {
            return ge::GRAPH_FAILED;
        }
    }

    const int32_t mod = polyDegree * 2;
    int32_t kMod = k % mod;
    if (kMod < 0) {
        kMod += mod;
    }
    if (kMod != mod - 1) {
        return ge::GRAPH_FAILED;
    }

    context->SetTilingKey(1);

    uint64_t ubSize = 0;
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t aivNum = platform.GetCoreNumAiv();
    if (aivNum == 0) {
        aivNum = 1;
    }

    const uint32_t blockDim = std::min<uint32_t>(static_cast<uint32_t>(numRns), aivNum);
    const uint32_t headCoreRows =
        static_cast<uint32_t>((numRns + static_cast<int32_t>(blockDim) - 1) / static_cast<int32_t>(blockDim));
    const uint32_t tailCoreRows = headCoreRows > 0 ? headCoreRows - 1 : 0;
    const uint32_t tailCoreNum = headCoreRows == 0 ? 0 :
        headCoreRows * blockDim > static_cast<uint32_t>(numRns)
            ? headCoreRows * blockDim - static_cast<uint32_t>(numRns)
            : 0;
    const uint32_t headCoreNum = blockDim - tailCoreNum;

    const uint32_t hasHeadElement = polyDegree > 0 ? 1U : 0U;
    const uint32_t bodyLength = polyDegree > 0 ? static_cast<uint32_t>(polyDegree - 1) : 0U;
    const uint32_t prefixBodyLength =
        hasHeadElement != 0U ? std::min<uint32_t>(bodyLength, kPrefixAlignElems - hasHeadElement) : 0U;
    const uint32_t mainBodyLength = bodyLength - prefixBodyLength;

    uint32_t tileLength = 0;
    uint32_t tileNum = 0;
    uint32_t lastTileLength = 0;
    if (mainBodyLength > 0) {
        const uint32_t availableUb =
            static_cast<uint32_t>(ubSize > kReservedUbBytes ? ubSize - kReservedUbBytes : ubSize);
        const uint32_t usableUb =
            availableUb > kReverseFixedUbBytes ? availableUb - kReverseFixedUbBytes : 0U;
        tileLength = usableUb / kReversePerElemUbBudget;
        const uint32_t alignedTileLength = AlignDown(tileLength, kTileAlignElems);
        tileLength = alignedTileLength > kTileAlignElems ? alignedTileLength : kTileAlignElems;
        tileLength = std::min<uint32_t>(tileLength, mainBodyLength);
        if (tileLength == 0) {
            tileLength = std::min<uint32_t>(kTileAlignElems, mainBodyLength);
        }

        const uint32_t tileElemsPerBlock = kBlockSizeBytes / kOutputElemBytes;
        const uint32_t blockAlignedTile = AlignDown(tileLength, tileElemsPerBlock);
        tileLength = blockAlignedTile > tileElemsPerBlock ? blockAlignedTile : tileElemsPerBlock;
        tileLength = std::min<uint32_t>(tileLength, mainBodyLength);

        tileNum = mainBodyLength / tileLength;
        lastTileLength = mainBodyLength % tileLength;
        if (lastTileLength == 0) {
            lastTileLength = tileLength;
            if (tileNum > 0) {
                tileNum -= 1;
            }
        }
    }

    std::array<int32_t, AUTO_OP_MAX_RNS> qArrayStorage = {};
    for (int32_t i = 0; i < numRns; ++i) {
        qArrayStorage[static_cast<size_t>(i)] = qArray[static_cast<size_t>(i)];
    }

    AutoOpTilingData tiling;
    tiling.set_numRns(static_cast<uint32_t>(numRns));
    tiling.set_polyDegree(static_cast<uint32_t>(polyDegree));
    tiling.set_headCoreNum(headCoreNum);
    tiling.set_headCoreRows(headCoreRows);
    tiling.set_tailCoreNum(tailCoreNum);
    tiling.set_tailCoreRows(tailCoreRows);
    tiling.set_bodyLength(bodyLength);
    tiling.set_prefixBodyLength(prefixBodyLength);
    tiling.set_tileNum(tileNum);
    tiling.set_tileLength(tileLength);
    tiling.set_lastTileLength(lastTileLength);
    tiling.set_hasHeadElement(hasHeadElement);
    tiling.set_qArray(qArrayStorage.data());

    context->SetBlockDim(blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    *yShape = *xShape;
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
class AutoOp : public OpDef {
public:
    explicit AutoOp(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("byte_offsets_32")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sign_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("dst")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("num_rns").AttrType(REQUIRED).Int();
        this->Attr("poly_degree").AttrType(REQUIRED).Int();
        this->Attr("k").AttrType(REQUIRED).Int();
        this->Attr("q_array").AttrType(REQUIRED).ListInt();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(AutoOp);
}  // namespace ops
