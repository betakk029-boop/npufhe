#include <algorithm>
#include <cstdio>
#include <vector>

#include "b_conv_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace std;
using namespace matmul_tiling;

namespace optiling {
namespace {

constexpr int32_t BYTE_LANES = 4;
constexpr int32_t DEFAULT_FIXED_SHIFT = 50;
constexpr uint32_t WORKSPACE_ALIGN_BYTES = 512;
constexpr uint64_t MIN_MATMUL_UB_BUDGET_BYTES = 64ULL * 1024ULL;
constexpr uint64_t UB_RESERVE_BYTES = 32ULL * 1024ULL;
constexpr uint64_t L1_RESERVE_BYTES = 16ULL * 1024ULL;

struct CoreMemBudget {
    uint64_t ubBytes = 0;
    uint64_t l1Bytes = 0;
    uint64_t l0CBytes = 0;
};

static inline uint32_t AlignUp(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    return ((value + align - 1U) / align) * align;
}

static inline uint32_t DivRoundUp(uint32_t value, uint32_t divisor)
{
    if (divisor == 0U) {
        return 0U;
    }
    return (value + divisor - 1U) / divisor;
}

static inline CoreMemBudget QueryCoreMemBudget(platform_ascendc::PlatformAscendC& platform)
{
    CoreMemBudget budget;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, budget.ubBytes);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, budget.l1Bytes);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, budget.l0CBytes);
    return budget;
}

static inline CoreMemBudget BuildMatmulBudget(const CoreMemBudget& platformBudget)
{
    CoreMemBudget budget = platformBudget;
    if (budget.ubBytes > UB_RESERVE_BYTES) {
        budget.ubBytes -= UB_RESERVE_BYTES;
    }
    if (budget.l1Bytes > L1_RESERVE_BYTES) {
        budget.l1Bytes -= L1_RESERVE_BYTES;
    }
    if (platformBudget.ubBytes >= MIN_MATMUL_UB_BUDGET_BYTES && budget.ubBytes < MIN_MATMUL_UB_BUDGET_BYTES) {
        budget.ubBytes = MIN_MATMUL_UB_BUDGET_BYTES;
    }
    return budget;
}

static inline void ApplyMatmulBufferSpace(MultiCoreMatmulTiling& matmulTiling, const CoreMemBudget& budget)
{
    const int64_t l1Bytes = budget.l1Bytes > 0 ? static_cast<int64_t>(budget.l1Bytes) : -1;
    const int64_t l0CBytes = budget.l0CBytes > 0 ? static_cast<int64_t>(budget.l0CBytes) : -1;
    const int64_t ubBytes = budget.ubBytes > 0 ? static_cast<int64_t>(budget.ubBytes) : -1;
    matmulTiling.SetBufferSpace(l1Bytes, l0CBytes, ubBytes);
}

static inline vector<int32_t> GetTensorShape(gert::TilingContext* context, int32_t index)
{
    gert::Shape originShape = context->GetInputTensor(index)->GetOriginShape();
    int32_t dimNum = originShape.GetDimNum();
    vector<int32_t> shape(dimNum);
    for (int32_t i = 0; i < dimNum; ++i) {
        shape[i] = originShape[i];
    }
    return shape;
}

static inline bool ReadListIntAttr(gert::TilingContext* context, size_t index, vector<int32_t>& out)
{
    if (context->GetAttrs() == nullptr) {
        return false;
    }
    const auto* attr = context->GetAttrs()->GetListInt(index);
    if (attr == nullptr) {
        return false;
    }
    out.resize(attr->GetSize());
    const auto* data = attr->GetData();
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<int32_t>(data[i]);
    }
    return true;
}

constexpr uint32_t STAGE_BUFFER_HEADER_BYTES = WORKSPACE_ALIGN_BYTES;

enum class BConvV2TilingMode : uint32_t {
    Fused = 0,
    Stage1 = 1,
    Stage2 = 2,
    Stage3 = 3,
};

struct BConvV2CommonAttrs {
    int32_t numSrcBases = -1;
    int32_t numDstBases = -1;
    int32_t polyDegree = -1;
    int32_t fixedShift = DEFAULT_FIXED_SHIFT;
    vector<int32_t> srcBases;
    vector<int32_t> dstBases;
    vector<int32_t> qHatInvModQ;
    vector<int32_t> qHatInvModQShoup;
    vector<int32_t> srcBasesInvFixed;
    vector<int32_t> errorCompCoefs;
    vector<int32_t> errorCompCoefsShoup;
    vector<int32_t> mergeBaseShoup;
};

static ge::graphStatus ParseCommonAttrs(gert::TilingContext* context, BConvV2CommonAttrs& attrs)
{
    if (context->GetAttrs() != nullptr) {
        if (const int64_t* attrNumSrcBases = context->GetAttrs()->GetInt(0)) {
            attrs.numSrcBases = static_cast<int32_t>(*attrNumSrcBases);
        }
        if (const int64_t* attrNumDstBases = context->GetAttrs()->GetInt(1)) {
            attrs.numDstBases = static_cast<int32_t>(*attrNumDstBases);
        }
        if (const int64_t* attrPolyDegree = context->GetAttrs()->GetInt(2)) {
            attrs.polyDegree = static_cast<int32_t>(*attrPolyDegree);
        }
        if (const int64_t* attrFixedShift = context->GetAttrs()->GetInt(3)) {
            attrs.fixedShift = static_cast<int32_t>(*attrFixedShift);
        }
    }

    if (!ReadListIntAttr(context, 4, attrs.srcBases) ||
        !ReadListIntAttr(context, 5, attrs.dstBases) ||
        !ReadListIntAttr(context, 6, attrs.qHatInvModQ) ||
        !ReadListIntAttr(context, 7, attrs.qHatInvModQShoup) ||
        !ReadListIntAttr(context, 8, attrs.srcBasesInvFixed) ||
        !ReadListIntAttr(context, 9, attrs.errorCompCoefs) ||
        !ReadListIntAttr(context, 10, attrs.errorCompCoefsShoup) ||
        !ReadListIntAttr(context, 11, attrs.mergeBaseShoup)) {
        return ge::GRAPH_FAILED;
    }

    if (attrs.numSrcBases <= 0 || attrs.numDstBases <= 0 || attrs.polyDegree <= 0 || attrs.fixedShift <= 32) {
        return ge::GRAPH_FAILED;
    }
    if (attrs.numSrcBases > BCONV_MAX_SRC_BASES || attrs.numDstBases > BCONV_MAX_DST_BASES) {
        return ge::GRAPH_FAILED;
    }
    if (static_cast<int32_t>(attrs.srcBases.size()) != attrs.numSrcBases ||
        static_cast<int32_t>(attrs.qHatInvModQ.size()) != attrs.numSrcBases ||
        static_cast<int32_t>(attrs.qHatInvModQShoup.size()) != attrs.numSrcBases ||
        static_cast<int32_t>(attrs.srcBasesInvFixed.size()) != attrs.numSrcBases ||
        static_cast<int32_t>(attrs.dstBases.size()) != attrs.numDstBases ||
        static_cast<int32_t>(attrs.errorCompCoefs.size()) != attrs.numDstBases ||
        static_cast<int32_t>(attrs.errorCompCoefsShoup.size()) != attrs.numDstBases ||
        static_cast<int32_t>(attrs.mergeBaseShoup.size()) != attrs.numDstBases) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateXAndLhsInputs(gert::TilingContext* context,
                                             const BConvV2CommonAttrs& attrs,
                                             int32_t xIndex,
                                             int32_t lhsIndex)
{
    if (context->GetInputTensor(xIndex)->GetDataType() != ge::DT_INT32 ||
        context->GetInputTensor(lhsIndex)->GetDataType() != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }

    vector<int32_t> xShape = GetTensorShape(context, xIndex);
    vector<int32_t> lhsShape = GetTensorShape(context, lhsIndex);
    if (xShape.size() != 2 || lhsShape.size() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (xShape[0] != attrs.numSrcBases || xShape[1] != attrs.polyDegree) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateStageBufferInput(gert::TilingContext* context, int32_t index)
{
    if (context->GetInputTensor(index)->GetDataType() != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }
    vector<int32_t> stageShape = GetTensorShape(context, index);
    if (stageShape.size() != 1) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateStage2Inputs(gert::TilingContext* context)
{
    if (context->GetInputTensor(0)->GetDataType() != ge::DT_INT8) {
        return ge::GRAPH_FAILED;
    }
    vector<int32_t> lhsShape = GetTensorShape(context, 0);
    if (lhsShape.size() != 2) {
        return ge::GRAPH_FAILED;
    }
    return ValidateStageBufferInput(context, 1);
}

static ge::graphStatus BuildCommonTiling(gert::TilingContext* context,
                                         const BConvV2CommonAttrs& attrs,
                                         BConvV2TilingMode mode,
                                         const char* logLabel,
                                         int32_t lhsInputIndex)
{
    const uint32_t cubeM = static_cast<uint32_t>(attrs.numDstBases * BYTE_LANES);
    const uint32_t cubeN = static_cast<uint32_t>(attrs.polyDegree);
    const uint32_t cubeK = static_cast<uint32_t>(attrs.numSrcBases * BYTE_LANES);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const CoreMemBudget coreMemBudget = QueryCoreMemBudget(ascendcPlatform);
    const CoreMemBudget matmulBudget = BuildMatmulBudget(coreMemBudget);
    const uint32_t availableAivNum = std::max<uint32_t>(1U, ascendcPlatform.GetCoreNumAiv());
    const uint32_t availableAicNum = std::max<uint32_t>(1U, ascendcPlatform.GetCoreNumAic());
    const uint32_t effectiveCoreCount =
        std::max<uint32_t>(1U,
                           std::min<uint32_t>(
                               cubeN,
                               std::min<uint32_t>(std::min<uint32_t>(availableAivNum, availableAicNum),
                                                  static_cast<uint32_t>(BCONV_MAX_CORE_COUNT))));
    const uint32_t logicalVecSliceNum = effectiveCoreCount;
    const uint32_t mixBlockDim = effectiveCoreCount;
    const uint32_t cubeSingleN = DivRoundUp(cubeN, effectiveCoreCount);

    MultiCoreMatmulTiling probeCubeTiling(ascendcPlatform);
    probeCubeTiling.SetDim(1);
    probeCubeTiling.SetAType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    probeCubeTiling.SetBType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    probeCubeTiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    probeCubeTiling.SetBias(false);
    probeCubeTiling.SetShape(cubeM, cubeSingleN, cubeK);
    probeCubeTiling.SetOrgShape(cubeM, cubeSingleN, cubeK);
    probeCubeTiling.SetTraverse(MatrixTraverse::FIRSTM);
    probeCubeTiling.SetFixSplit(-1, -1, -1);
    ApplyMatmulBufferSpace(probeCubeTiling, matmulBudget);

    TCubeTiling probeCubeTilingData;
    if (probeCubeTiling.GetTiling(probeCubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t baseM = std::max<uint32_t>(probeCubeTilingData.get_baseM(), 1U);
    const uint32_t baseN = std::max<uint32_t>(probeCubeTilingData.get_baseN(), 1U);
    const uint32_t baseK = std::max<uint32_t>(probeCubeTilingData.get_baseK(), 1U);
    const uint32_t paddedCubeM = AlignUp(cubeM, baseM);
    const uint32_t paddedCubeSingleN = AlignUp(cubeSingleN, baseN);
    const uint32_t paddedCubeK = AlignUp(cubeK, baseK);
    const bool useInternalPad = cubeM < baseM || cubeSingleN < baseN || cubeK < baseK;
    if (lhsInputIndex >= 0) {
        vector<int32_t> lhsShape = GetTensorShape(context, lhsInputIndex);
        const int32_t expectedLhsRows = static_cast<int32_t>(useInternalPad ? paddedCubeM : cubeM);
        const int32_t expectedLhsCols = static_cast<int32_t>(useInternalPad ? paddedCubeK : cubeK);
        if (lhsShape.size() != 2 || lhsShape[0] != expectedLhsRows || lhsShape[1] != expectedLhsCols) {
            return ge::GRAPH_FAILED;
        }
    }

    MultiCoreMatmulTiling cubeTiling(ascendcPlatform);
    cubeTiling.SetDim(1);
    cubeTiling.SetAType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetBType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    cubeTiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    cubeTiling.SetBias(false);
    cubeTiling.SetShape(static_cast<int32_t>(useInternalPad ? paddedCubeM : cubeM),
                        static_cast<int32_t>(useInternalPad ? paddedCubeSingleN : cubeSingleN),
                        static_cast<int32_t>(useInternalPad ? paddedCubeK : cubeK));
    cubeTiling.SetOrgShape(static_cast<int32_t>(useInternalPad ? paddedCubeM : cubeM),
                           static_cast<int32_t>(useInternalPad ? paddedCubeSingleN : cubeSingleN),
                           static_cast<int32_t>(useInternalPad ? paddedCubeK : cubeK));
    cubeTiling.SetTraverse(MatrixTraverse::FIRSTM);
    cubeTiling.SetFixSplit(-1, -1, -1);
    ApplyMatmulBufferSpace(cubeTiling, matmulBudget);

    BConvTilingData tiling;
    if (cubeTiling.GetTiling(tiling.cubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }
    matmul_tiling::SysTilingTempBufSize matmulTmpBufSize;
    if (MultiCoreMatmulGetTmpBufSize(tiling.cubeTilingData, matmulTmpBufSize) == -1) {
        return ge::GRAPH_FAILED;
    }
    tiling.cubeTilingData.set_usedCoreNum(1);
    tiling.cubeTilingData.set_stepM(1);
    tiling.cubeTilingData.set_stepN(1);
    int32_t singleCoreM = 0;
    int32_t singleCoreN = 0;
    int32_t singleCoreK = 0;
    if (cubeTiling.GetSingleShape(singleCoreM, singleCoreN, singleCoreK) == -1) {
        return ge::GRAPH_FAILED;
    }
    const int32_t matmulUsedCoreNum = 1;
    const int32_t cubeCoreMDim = 1;
    const int32_t cubeCoreNDim = 1;
    if (effectiveCoreCount == 0U || effectiveCoreCount > static_cast<uint32_t>(BCONV_MAX_CORE_COUNT) ||
        cubeCoreMDim <= 0 || cubeCoreNDim <= 0 ||
        singleCoreM <= 0 || singleCoreN <= 0 || singleCoreK <= 0) {
        return ge::GRAPH_FAILED;
    }

    MultiCoreMatmulTiling padCubeTiling(ascendcPlatform);
    padCubeTiling.SetDim(1);
    padCubeTiling.SetAType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    padCubeTiling.SetBType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT8);
    padCubeTiling.SetCType(TPosition::GM, CubeFormat::ND, matmul_tiling::DataType::DT_INT32);
    padCubeTiling.SetBias(false);
    padCubeTiling.SetShape(
        static_cast<int32_t>(paddedCubeM), static_cast<int32_t>(paddedCubeSingleN), static_cast<int32_t>(paddedCubeK));
    padCubeTiling.SetOrgShape(
        static_cast<int32_t>(paddedCubeM), static_cast<int32_t>(paddedCubeSingleN), static_cast<int32_t>(paddedCubeK));
    padCubeTiling.SetTraverse(MatrixTraverse::FIRSTM);
    padCubeTiling.SetFixSplit(-1, -1, -1);
    ApplyMatmulBufferSpace(padCubeTiling, matmulBudget);
    if (padCubeTiling.GetTiling(tiling.padCubeTilingData) == -1) {
        return ge::GRAPH_FAILED;
    }
    matmul_tiling::SysTilingTempBufSize padMatmulTmpBufSize;
    if (MultiCoreMatmulGetTmpBufSize(tiling.padCubeTilingData, padMatmulTmpBufSize) == -1) {
        return ge::GRAPH_FAILED;
    }
    tiling.padCubeTilingData.set_usedCoreNum(1);
    tiling.padCubeTilingData.set_stepM(1);
    tiling.padCubeTilingData.set_stepN(1);

    const uint32_t workspaceHeaderBytes =
        mode == BConvV2TilingMode::Fused ? 0U : static_cast<uint32_t>(STAGE_BUFFER_HEADER_BYTES);
    const uint32_t rhsStoredRows = useInternalPad ? paddedCubeK : cubeK;
    const uint32_t rhsStoredCols = useInternalPad ? paddedCubeSingleN : cubeSingleN;
    const uint32_t rhsElemCount = effectiveCoreCount * rhsStoredRows * rhsStoredCols;
    const uint32_t vElemCount = effectiveCoreCount * cubeSingleN;
    const uint32_t zElemCount = effectiveCoreCount * cubeM * cubeSingleN;
    const uint32_t rhsWorkspaceOffsetBytes = workspaceHeaderBytes;
    const uint32_t rhsWorkspaceBytes = AlignUp(rhsElemCount * sizeof(int8_t), WORKSPACE_ALIGN_BYTES);
    const uint32_t vWorkspaceOffsetBytes = AlignUp(rhsWorkspaceOffsetBytes + rhsWorkspaceBytes, WORKSPACE_ALIGN_BYTES);
    const uint32_t vWorkspaceBytes = AlignUp(vElemCount * sizeof(int32_t), WORKSPACE_ALIGN_BYTES);
    const uint32_t zWorkspaceOffsetBytes = AlignUp(vWorkspaceOffsetBytes + vWorkspaceBytes, WORKSPACE_ALIGN_BYTES);
    const uint32_t zWorkspaceBytes = AlignUp(zElemCount * sizeof(int32_t), WORKSPACE_ALIGN_BYTES);
    const uint32_t lhsPadElemCount = 0U;
    const uint32_t zPadElemCount = effectiveCoreCount * paddedCubeM * paddedCubeSingleN;
    const uint32_t lhsPadWorkspaceOffsetBytes = AlignUp(zWorkspaceOffsetBytes + zWorkspaceBytes, WORKSPACE_ALIGN_BYTES);
    const uint32_t lhsPadWorkspaceBytes = AlignUp(lhsPadElemCount * sizeof(int8_t), WORKSPACE_ALIGN_BYTES);
    const uint32_t rhsPadWorkspaceOffsetBytes =
        AlignUp(lhsPadWorkspaceOffsetBytes + lhsPadWorkspaceBytes, WORKSPACE_ALIGN_BYTES);
    const uint32_t rhsPadWorkspaceBytes = 0U;
    const uint32_t zPadWorkspaceOffsetBytes =
        AlignUp(rhsPadWorkspaceOffsetBytes + rhsPadWorkspaceBytes, WORKSPACE_ALIGN_BYTES);
    const uint32_t zPadWorkspaceBytes = AlignUp(zPadElemCount * sizeof(int32_t), WORKSPACE_ALIGN_BYTES);

    tiling.set_numSrcBases(attrs.numSrcBases);
    tiling.set_numDstBases(attrs.numDstBases);
    tiling.set_polyDegree(attrs.polyDegree);
    tiling.set_fixedShift(attrs.fixedShift);
    tiling.set_logicalVecSliceNum(static_cast<int32_t>(logicalVecSliceNum));
    tiling.set_mixBlockDim(static_cast<int32_t>(mixBlockDim));
    tiling.set_coreCount(static_cast<int32_t>(effectiveCoreCount));
    tiling.set_cubeCoreMDim(cubeCoreMDim);
    tiling.set_cubeCoreNDim(cubeCoreNDim);
    tiling.set_srcBases(const_cast<int32_t*>(attrs.srcBases.data()));
    tiling.set_dstBases(const_cast<int32_t*>(attrs.dstBases.data()));
    tiling.set_qHatInvModQ(const_cast<int32_t*>(attrs.qHatInvModQ.data()));
    tiling.set_qHatInvModQShoup(const_cast<int32_t*>(attrs.qHatInvModQShoup.data()));
    tiling.set_srcBasesInvFixed(const_cast<int32_t*>(attrs.srcBasesInvFixed.data()));
    tiling.set_errorCompCoefs(const_cast<int32_t*>(attrs.errorCompCoefs.data()));
    tiling.set_errorCompCoefsShoup(const_cast<int32_t*>(attrs.errorCompCoefsShoup.data()));
    tiling.set_mergeBaseShoup(const_cast<int32_t*>(attrs.mergeBaseShoup.data()));
    tiling.set_rhsWorkspaceOffsetBytes(rhsWorkspaceOffsetBytes);
    tiling.set_rhsWorkspaceBytes(rhsWorkspaceBytes);
    tiling.set_vWorkspaceOffsetBytes(vWorkspaceOffsetBytes);
    tiling.set_vWorkspaceBytes(vWorkspaceBytes);
    tiling.set_zWorkspaceOffsetBytes(zWorkspaceOffsetBytes);
    tiling.set_zWorkspaceBytes(zWorkspaceBytes);
    tiling.set_lhsPadWorkspaceOffsetBytes(lhsPadWorkspaceOffsetBytes);
    tiling.set_lhsPadWorkspaceBytes(lhsPadWorkspaceBytes);
    tiling.set_rhsPadWorkspaceOffsetBytes(rhsPadWorkspaceOffsetBytes);
    tiling.set_rhsPadWorkspaceBytes(rhsPadWorkspaceBytes);
    tiling.set_zPadWorkspaceOffsetBytes(zPadWorkspaceOffsetBytes);
    tiling.set_zPadWorkspaceBytes(zPadWorkspaceBytes);
    tiling.set_rhsElemCount(rhsElemCount);
    tiling.set_vElemCount(vElemCount);
    tiling.set_zElemCount(zElemCount);
    tiling.set_cubeM(cubeM);
    tiling.set_cubeN(cubeN);
    tiling.set_cubeK(cubeK);
    tiling.set_cubeSingleN(cubeSingleN);
    const uint64_t mainTmpUbSize = matmulTmpBufSize.ubSize > 0 ? static_cast<uint64_t>(matmulTmpBufSize.ubSize) : 0ULL;
    const uint64_t padTmpUbSize =
        padMatmulTmpBufSize.ubSize > 0 ? static_cast<uint64_t>(padMatmulTmpBufSize.ubSize) : 0ULL;
    tiling.set_matmulTmpUbSize(static_cast<uint32_t>(std::max<uint64_t>(mainTmpUbSize, padTmpUbSize)));

    context->SetTilingKey(1);
    context->SetBlockDim(effectiveCoreCount);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    std::fprintf(stderr,
                 "[%s tiling] poly=%u cubeM=%u cubeN=%u cubeK=%u logicalVec=%u requestedMixBlockDim=%u "
                 "availableAic=%u availableAiv=%u effectiveCoreCount=%u coeffPerCore=%u "
                 "matmulUsedCoreNum=%d cubeBlockDim=%d cubeMDim=%d cubeNDim=%d "
                 "tilingM=%u tilingN=%u tilingKa=%u tilingKb=%u singleCoreM=%d singleCoreN=%d "
                 "singleCoreK=%d baseM=%u baseN=%u baseK=%u stepM=%u stepN=%u stepKa=%u stepKb=%u depthA1=%u "
                 "depthB1=%u dbL0A=%u dbL0B=%u dbL0C=%u useInternalPad=%u paddedM=%u paddedN=%u paddedK=%u "
                 "workspaceHeader=%u hiddenWorkspaceMode=%u\n",
                 logLabel,
                 cubeN,
                 cubeM,
                 cubeN,
                 cubeK,
                 logicalVecSliceNum,
                 mixBlockDim,
                 availableAicNum,
                 availableAivNum,
                 effectiveCoreCount,
                 cubeSingleN,
                 matmulUsedCoreNum,
                 static_cast<int32_t>(effectiveCoreCount),
                 cubeCoreMDim,
                 cubeCoreNDim,
                 tiling.cubeTilingData.get_M(),
                 tiling.cubeTilingData.get_N(),
                 tiling.cubeTilingData.get_Ka(),
                 tiling.cubeTilingData.get_Kb(),
                 singleCoreM,
                 singleCoreN,
                 singleCoreK,
                 tiling.cubeTilingData.get_baseM(),
                 tiling.cubeTilingData.get_baseN(),
                 tiling.cubeTilingData.get_baseK(),
                 tiling.cubeTilingData.get_stepM(),
                 tiling.cubeTilingData.get_stepN(),
                 tiling.cubeTilingData.get_stepKa(),
                 tiling.cubeTilingData.get_stepKb(),
                 tiling.cubeTilingData.get_depthA1(),
                 tiling.cubeTilingData.get_depthB1(),
                 tiling.cubeTilingData.get_dbL0A(),
                 tiling.cubeTilingData.get_dbL0B(),
                 tiling.cubeTilingData.get_dbL0C(),
                 static_cast<uint32_t>(useInternalPad),
                 paddedCubeM,
                 paddedCubeSingleN,
                 paddedCubeK,
                 workspaceHeaderBytes,
                 static_cast<uint32_t>(mode));

    const size_t userWorkspaceSize = static_cast<size_t>(zPadWorkspaceOffsetBytes + zPadWorkspaceBytes);
    const size_t systemWorkspaceSize =
        mode == BConvV2TilingMode::Fused || mode == BConvV2TilingMode::Stage2
            ? static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize()) * 8U
            : 0U;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    switch (mode) {
        case BConvV2TilingMode::Fused:
            currentWorkspace[0] = userWorkspaceSize + systemWorkspaceSize;
            break;
        case BConvV2TilingMode::Stage1:
            currentWorkspace[0] = 0U;
            break;
        case BConvV2TilingMode::Stage2:
            currentWorkspace[0] = systemWorkspaceSize;
            break;
        case BConvV2TilingMode::Stage3:
            currentWorkspace[0] = 0U;
            break;
    }
    return ge::GRAPH_SUCCESS;
}

}  // namespace

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    BConvV2CommonAttrs attrs;
    if (ParseCommonAttrs(context, attrs) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ValidateXAndLhsInputs(context, attrs, 0, 1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return BuildCommonTiling(context, attrs, BConvV2TilingMode::Fused, "BConv", 1);
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    const int64_t* attrNumDstBases = context->GetAttrs() == nullptr ? nullptr : context->GetAttrs()->GetInt(1);
    if (xShape->GetDimNum() != 2 || attrNumDstBases == nullptr || *attrNumDstBases <= 0) {
        return GRAPH_FAILED;
    }

    gert::Shape* yShape = context->GetOutputShape(0);
    yShape->SetDimNum(2);
    (*yShape)[0] = *attrNumDstBases;
    (*yShape)[1] = (*xShape)[1];
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class BConv : public OpDef {
public:
    explicit BConv(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lhs_dense")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("num_src_bases").Int();
        this->Attr("num_dst_bases").Int();
        this->Attr("poly_degree").Int();
        this->Attr("fixed_shift").Int();
        this->Attr("src_bases").AttrType(REQUIRED).ListInt();
        this->Attr("dst_bases").AttrType(REQUIRED).ListInt();
        this->Attr("q_hat_inv_mod_q").AttrType(REQUIRED).ListInt();
        this->Attr("q_hat_inv_mod_q_shoup").AttrType(REQUIRED).ListInt();
        this->Attr("src_bases_inv_fixed").AttrType(REQUIRED).ListInt();
        this->Attr("error_comp_coefs").AttrType(REQUIRED).ListInt();
        this->Attr("error_comp_coefs_shoup").AttrType(REQUIRED).ListInt();
        this->Attr("merge_base_shoup").AttrType(REQUIRED).ListInt();

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(BConv);

}  // namespace ops
