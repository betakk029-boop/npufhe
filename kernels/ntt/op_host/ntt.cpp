#include "ntt_tiling.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

using namespace matmul_tiling;

namespace {
constexpr uint32_t kBufferNum = 2U;
constexpr uint32_t kStage2ToStage3RingSize = 4U;
constexpr uint32_t kStage4ToStage5RingSize = 4U;
constexpr uint32_t kChunkCount = 4U;
constexpr uint32_t kVecMinAlignCoeff = 32U;
constexpr uint32_t kMaxVectorRepeat = 255U;
constexpr uint32_t kVectorRepeatWidth = 32U;

static int32_t NextClosurePublishEpoch()
{
    static int32_t epoch = 1;
    const int32_t current = epoch;
    epoch = (epoch == INT32_MAX) ? 1 : (epoch + 1);
    return current;
}

constexpr uint32_t kFixedStage1SoaTileLength = 2560U;
constexpr uint32_t kFixedStage2SoaTileCoeff = 2560U * 4U;
constexpr uint32_t kFixedStage4Mm2CubeSoaTileCoeff = 2560U * 4U;
constexpr uint32_t kFixedStage5SoaTileCoeff = 2560U;
constexpr uint32_t kDefaultFixedBatNtt5StageCoreDim = 0U;
constexpr const char* kBatNtt5StageFixedCoreDimEnv = "BAT_NTT_5STAGE_FIXED_CORE_DIM";

constexpr uint32_t kStage1UbBytesPerCoeff = 32U;
constexpr uint32_t kStage3FusedUbBytesPerCoeff = 76U;
constexpr uint64_t kMinMatmulUbBudgetBytes = 64ULL * 1024ULL;
constexpr uint64_t kMatmulUbReserveBytes = 32ULL * 1024ULL;
constexpr uint64_t kMatmulL1ReserveBytes = 16ULL * 1024ULL;
constexpr uint64_t kStage5UbReserveBytes = 8ULL * 1024ULL;
constexpr uint32_t kStage5RowTensorCount = 5U;
constexpr uint32_t kStage5ScratchTensorCount = 2U;

constexpr int32_t kOpBatNtt5StageTileV3 = 57;

struct ShapeInfo {
    int32_t limbCount = 0;
    int32_t n1 = 0;
    int32_t n2 = 0;
};

struct CoreMemBudget {
    uint64_t ubBytes = 0;
    uint64_t l1Bytes = 0;
    uint64_t l0CBytes = 0;
};

struct Stage1TilePlan {
    uint32_t tileNum = 0;
    uint32_t tileLength = 0;
    uint32_t lastTileLength = 0;
    uint32_t tilesPerLimb = 0;
};

struct RowTilePlan {
    uint32_t fullTileCount = 0;
    uint32_t tileRows = 0;
    uint32_t lastTileRows = 0;
    uint32_t tilesPerLimb = 0;
};

static RowTilePlan BuildRowTilePlan(uint32_t totalRows, uint32_t tileRows)
{
    RowTilePlan plan;
    if (totalRows == 0U || tileRows == 0U) {
        return plan;
    }
    const uint32_t fullTileCount = totalRows / tileRows;
    const uint32_t tailRows = totalRows % tileRows;
    plan.fullTileCount = fullTileCount;
    plan.tileRows = tileRows;
    plan.lastTileRows = (tailRows == 0U) ? tileRows : tailRows;
    plan.tilesPerLimb = fullTileCount + ((tailRows == 0U) ? 0U : 1U);
    return plan;
}

static bool IsRowTilePlanValid(const RowTilePlan& plan)
{
    return plan.tileRows > 0U && plan.lastTileRows > 0U && plan.tilesPerLimb > 0U;
}

static bool IsScaledRowTilePlanMatch(const RowTilePlan& plan, const RowTilePlan& pipelinePlan, uint32_t rowScale)
{
    return plan.fullTileCount == pipelinePlan.fullTileCount && plan.tileRows == pipelinePlan.tileRows * rowScale &&
           plan.lastTileRows == pipelinePlan.lastTileRows * rowScale && plan.tilesPerLimb == pipelinePlan.tilesPerLimb;
}

static bool IsRowTilePlanMatch(const RowTilePlan& plan, const RowTilePlan& pipelinePlan)
{
    return IsScaledRowTilePlanMatch(plan, pipelinePlan, 1U);
}

static uint32_t Gcd(uint32_t a, uint32_t b)
{
    while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint32_t Lcm(uint32_t a, uint32_t b)
{
    if (a == 0U || b == 0U) {
        return 0U;
    }
    return (a / Gcd(a, b)) * b;
}

static uint32_t AlignDown(uint32_t value, uint32_t align)
{
    if (align == 0U) {
        return value;
    }
    return (value / align) * align;
}

static uint64_t AlignUp64(uint64_t value, uint64_t align)
{
    if (align == 0U) {
        return value;
    }
    return ((value + align - 1U) / align) * align;
}

static bool GetShape3(gert::TilingContext* context, int32_t index, int32_t& d0, int32_t& d1, int32_t& d2)
{
    auto* tensor = context->GetInputTensor(index);
    if (tensor == nullptr) {
        return false;
    }
    auto shape = tensor->GetOriginShape();
    if (shape.GetDimNum() != 3) {
        return false;
    }
    d0 = static_cast<int32_t>(shape.GetDim(0));
    d1 = static_cast<int32_t>(shape.GetDim(1));
    d2 = static_cast<int32_t>(shape.GetDim(2));
    return true;
}

static bool GetShape5(
    gert::TilingContext* context, int32_t index, int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3, int32_t& d4)
{
    auto* tensor = context->GetInputTensor(index);
    if (tensor == nullptr) {
        return false;
    }
    auto shape = tensor->GetOriginShape();
    if (shape.GetDimNum() != 5) {
        return false;
    }
    d0 = static_cast<int32_t>(shape.GetDim(0));
    d1 = static_cast<int32_t>(shape.GetDim(1));
    d2 = static_cast<int32_t>(shape.GetDim(2));
    d3 = static_cast<int32_t>(shape.GetDim(3));
    d4 = static_cast<int32_t>(shape.GetDim(4));
    return true;
}

static bool ExtractFiveStageSoaShape(gert::TilingContext* context, ShapeInfo& shape)
{
    int32_t l0 = 0;
    int32_t n1 = 0;
    int32_t n2 = 0;
    int32_t l1 = 0;
    int32_t kOut = 0;
    int32_t rOut = 0;
    int32_t kIn = 0;
    int32_t rIn = 0;
    int32_t l2 = 0;
    int32_t w2n1 = 0;
    int32_t w2n2 = 0;
    int32_t lq = 0;
    int32_t oq = 0;
    int32_t tq = 0;
    int32_t lmu = 0;
    int32_t omu = 0;
    int32_t tmu = 0;
    int32_t l5 = 0;
    int32_t cIn = 0;
    int32_t kMid = 0;
    int32_t cOut = 0;
    int32_t kOutW3 = 0;
    if (!GetShape3(context, 0, l0, n1, n2) || !GetShape5(context, 1, l1, kOut, rOut, kIn, rIn) ||
        !GetShape3(context, 2, l2, w2n1, w2n2) || !GetShape3(context, 3, lq, oq, tq) ||
        !GetShape3(context, 4, lmu, omu, tmu) || !GetShape5(context, 5, l5, cIn, kMid, cOut, kOutW3)) {
        return false;
    }
    if (l0 <= 0 || n1 <= 0 || n2 <= 0) {
        return false;
    }
    if (l1 != l0 || kOut != static_cast<int32_t>(kChunkCount) || rOut != n1 ||
        kIn != static_cast<int32_t>(kChunkCount) || rIn != n1) {
        return false;
    }
    if (l2 != l0 || w2n1 != n1 || w2n2 != n2) {
        return false;
    }
    if (lq != l0 || oq != 1 || tq != 1 || lmu != l0 || omu != 1 || tmu != 1) {
        return false;
    }
    if (l5 != l0 || cIn != static_cast<int32_t>(kChunkCount) || kMid != n2 || cOut != static_cast<int32_t>(kChunkCount) ||
        kOutW3 != n2) {
        return false;
    }
    shape.limbCount = l0;
    shape.n1 = n1;
    shape.n2 = n2;
    return true;
}

static CoreMemBudget QueryCoreMemBudget(platform_ascendc::PlatformAscendC& platform)
{
    CoreMemBudget budget;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, budget.ubBytes);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, budget.l1Bytes);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, budget.l0CBytes);
    return budget;
}

static CoreMemBudget BuildMatmulBudget(const CoreMemBudget& platformBudget)
{
    CoreMemBudget budget = platformBudget;
    if (budget.ubBytes > kMatmulUbReserveBytes) {
        budget.ubBytes -= kMatmulUbReserveBytes;
    }
    if (budget.l1Bytes > kMatmulL1ReserveBytes) {
        budget.l1Bytes -= kMatmulL1ReserveBytes;
    }
    if (platformBudget.ubBytes >= kMinMatmulUbBudgetBytes && budget.ubBytes < kMinMatmulUbBudgetBytes) {
        budget.ubBytes = kMinMatmulUbBudgetBytes;
    }
    return budget;
}

static void ApplyMatmulBufferSpace(MultiCoreMatmulTiling& matmulTiling, const CoreMemBudget& budget)
{
    const int64_t l1Bytes = budget.l1Bytes > 0 ? static_cast<int64_t>(budget.l1Bytes) : -1;
    const int64_t l0CBytes = budget.l0CBytes > 0 ? static_cast<int64_t>(budget.l0CBytes) : -1;
    const int64_t ubBytes = budget.ubBytes > 0 ? static_cast<int64_t>(budget.ubBytes) : -1;
    matmulTiling.SetBufferSpace(l1Bytes, l0CBytes, ubBytes);
}

static uint32_t GetFixedBatNtt5StageCoreDim()
{
    const char* envValue = std::getenv(kBatNtt5StageFixedCoreDimEnv);
    if (envValue == nullptr || envValue[0] == '\0') {
        return kDefaultFixedBatNtt5StageCoreDim;
    }
    char* endPtr = nullptr;
    const unsigned long parsed = std::strtoul(envValue, &endPtr, 10);
    if (endPtr == envValue || (endPtr != nullptr && *endPtr != '\0') || parsed == 0UL) {
        std::fprintf(
            stderr,
            "[BatNtt5Stage tiling] ignore invalid %s=%s, fallback to default=%u\n",
            kBatNtt5StageFixedCoreDimEnv,
            envValue,
            kDefaultFixedBatNtt5StageCoreDim);
        return kDefaultFixedBatNtt5StageCoreDim;
    }
    return static_cast<uint32_t>(std::min<unsigned long>(parsed, static_cast<unsigned long>(UINT32_MAX)));
}

static uint32_t SelectLimbAlignedCoreNum(
    const platform_ascendc::PlatformAscendC& platform, uint32_t limbCount, uint32_t fixedCoreNum)
{
    const uint32_t aivNum = std::max<uint32_t>(1U, platform.GetCoreNumAiv());
    if (limbCount == 0U) {
        return 1U;
    }
    const uint32_t usedCoreUpperBound = std::min<uint32_t>(limbCount, optiling::BAT_NTT_5STAGE_MAX_CORE);
    const uint32_t legalUpperBound = std::max<uint32_t>(1U, std::min<uint32_t>(aivNum, usedCoreUpperBound));
    if (fixedCoreNum > 0U) {
        return std::max<uint32_t>(1U, std::min<uint32_t>(fixedCoreNum, legalUpperBound));
    }
    return legalUpperBound;
}

static uint32_t SelectTileDrivenCoreNum(
    const platform_ascendc::PlatformAscendC& platform, uint32_t globalTileTaskCount, uint32_t fixedCoreNum)
{
    const uint32_t aivNum = std::max<uint32_t>(1U, platform.GetCoreNumAiv());
    if (globalTileTaskCount == 0U) {
        return 1U;
    }
    const uint32_t legalUpperBound = std::max<uint32_t>(
        1U,
        std::min<uint32_t>(std::min<uint32_t>(aivNum, optiling::BAT_NTT_5STAGE_MAX_CORE), globalTileTaskCount));
    if (fixedCoreNum > 0U) {
        return std::max<uint32_t>(1U, std::min<uint32_t>(fixedCoreNum, legalUpperBound));
    }
    return legalUpperBound;
}

template <typename T>
static bool TryStoreTaskRangeValue(uint32_t value, T& out)
{
    if (value > static_cast<uint32_t>(std::numeric_limits<T>::max())) {
        return false;
    }
    out = static_cast<T>(value);
    return true;
}

template <typename T>
static bool FillCoreRangeArrays(uint32_t usedCoreNum,
                                uint32_t totalRangeCount,
                                std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE>& coreRangeBegin,
                                std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE>& coreRangeCount)
{
    const uint32_t base = (usedCoreNum == 0U) ? 0U : (totalRangeCount / usedCoreNum);
    const uint32_t rem = (usedCoreNum == 0U) ? 0U : (totalRangeCount % usedCoreNum);
    uint32_t cursor = 0U;
    for (uint32_t core = 0; core < usedCoreNum && core < optiling::BAT_NTT_5STAGE_MAX_CORE; ++core) {
        const uint32_t count = base + ((core < rem) ? 1U : 0U);
        if (!TryStoreTaskRangeValue(cursor, coreRangeBegin[core]) ||
            !TryStoreTaskRangeValue(count, coreRangeCount[core])) {
            return false;
        }
        cursor += count;
    }
    return true;
}

template <typename T>
static bool FillCoreTaskRangeArrays(uint32_t usedCoreNum,
                                    uint32_t totalTaskCount,
                                    std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE>& coreRangeBegin,
                                    std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE>& coreRangeCount)
{
    return FillCoreRangeArrays(usedCoreNum, totalTaskCount, coreRangeBegin, coreRangeCount);
}

template <typename T>
static bool FillCoreGlobalTileRangeArraysByLimb(
    uint32_t usedCoreNum,
    uint32_t limbCount,
    uint32_t tilesPerLimb,
    std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE>& coreRangeBegin,
    std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE>& coreRangeCount)
{
    std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE> coreLimbBegin = {};
    std::array<T, optiling::BAT_NTT_5STAGE_MAX_CORE> coreLimbCount = {};
    if (!FillCoreRangeArrays(usedCoreNum, limbCount, coreLimbBegin, coreLimbCount)) {
        return false;
    }
    for (uint32_t core = 0; core < usedCoreNum && core < optiling::BAT_NTT_5STAGE_MAX_CORE; ++core) {
        const uint32_t taskBegin = static_cast<uint32_t>(coreLimbBegin[core]) * tilesPerLimb;
        const uint32_t taskCount = static_cast<uint32_t>(coreLimbCount[core]) * tilesPerLimb;
        if (!TryStoreTaskRangeValue(taskBegin, coreRangeBegin[core]) ||
            !TryStoreTaskRangeValue(taskCount, coreRangeCount[core])) {
            return false;
        }
    }
    return true;
}

static bool TryBuildStage1TilePlan(
    uint32_t coeffPerLimb, uint32_t candidateTileLength, uint32_t tileAlignCoeff, Stage1TilePlan& plan)
{
    if (coeffPerLimb == 0U || candidateTileLength == 0U || tileAlignCoeff == 0U) {
        return false;
    }
    const uint32_t fullTiles = coeffPerLimb / candidateTileLength;
    const uint32_t rem = coeffPerLimb % candidateTileLength;
    uint32_t tileNum = 0U;
    uint32_t tileLength = candidateTileLength;
    uint32_t lastTileLength = 0U;
    if (rem == 0U) {
        if (fullTiles >= kBufferNum) {
            tileNum = fullTiles - kBufferNum;
            lastTileLength = candidateTileLength;
        } else if ((coeffPerLimb % kBufferNum) == 0U) {
            tileLength = coeffPerLimb / kBufferNum;
            lastTileLength = tileLength;
        } else {
            return false;
        }
    } else {
        if ((rem % kBufferNum) != 0U) {
            return false;
        }
        tileNum = fullTiles;
        lastTileLength = rem / kBufferNum;
    }
    if (tileNum == 0U) {
        tileLength = lastTileLength;
    }
    if (tileLength == 0U || lastTileLength == 0U || lastTileLength > tileLength) {
        return false;
    }
    if ((tileLength % tileAlignCoeff) != 0U || (lastTileLength % tileAlignCoeff) != 0U) {
        return false;
    }
    plan.tileNum = tileNum;
    plan.tileLength = tileLength;
    plan.lastTileLength = lastTileLength;
    plan.tilesPerLimb = tileNum + kBufferNum;
    return true;
}

static Stage1TilePlan ComputeStage1SoaTilePlan(uint64_t ubSize, uint32_t coeffPerLimb, uint32_t n2)
{
    Stage1TilePlan plan;
    if (coeffPerLimb == 0U || n2 == 0U) {
        return plan;
    }
    const uint32_t maxTileByUb =
        std::min<uint32_t>(static_cast<uint32_t>(ubSize / kStage1UbBytesPerCoeff), kMaxVectorRepeat * kVectorRepeatWidth);
    if (maxTileByUb == 0U || kFixedStage1SoaTileLength > maxTileByUb) {
        return plan;
    }
    const uint32_t tileAlignCoeff = Lcm(kVecMinAlignCoeff, std::max<uint32_t>(1U, n2));
    if (tileAlignCoeff == 0U) {
        return plan;
    }
    Stage1TilePlan forcedPlan;
    if (!TryBuildStage1TilePlan(coeffPerLimb, kFixedStage1SoaTileLength, tileAlignCoeff, forcedPlan)) {
        return plan;
    }
    return forcedPlan;
}

static Stage1TilePlan ComputeTaskDrivenStage1SoaTilePlan(uint64_t ubSize, uint32_t coeffPerLimb, uint32_t n2)
{
    Stage1TilePlan plan;
    if (coeffPerLimb == 0U || n2 == 0U) {
        return plan;
    }
    const uint32_t maxTileByUb =
        std::min<uint32_t>(static_cast<uint32_t>(ubSize / kStage1UbBytesPerCoeff), kMaxVectorRepeat * kVectorRepeatWidth);
    if (maxTileByUb == 0U) {
        return plan;
    }
    const uint32_t tileAlignCoeff = Lcm(kVecMinAlignCoeff, std::max<uint32_t>(1U, n2));
    if (tileAlignCoeff == 0U) {
        return plan;
    }
    const uint32_t upperBound = AlignDown(
        std::min<uint32_t>(std::min<uint32_t>(coeffPerLimb, maxTileByUb), kFixedStage1SoaTileLength), tileAlignCoeff);
    if (upperBound >= tileAlignCoeff) {
        for (uint32_t candidateTileLength = upperBound;; candidateTileLength -= tileAlignCoeff) {
            Stage1TilePlan uniformPlan;
            if (TryBuildStage1TilePlan(coeffPerLimb, candidateTileLength, tileAlignCoeff, uniformPlan) &&
                uniformPlan.tileLength == uniformPlan.lastTileLength) {
                return uniformPlan;
            }
            if (candidateTileLength == tileAlignCoeff) {
                break;
            }
        }
    }
    return ComputeStage1SoaTilePlan(ubSize, coeffPerLimb, n2);
}

static RowTilePlan ComputeStage2SoaRowTilePlan(uint32_t fullCubeM, uint32_t n2)
{
    if (fullCubeM == 0U || n2 == 0U || (kFixedStage2SoaTileCoeff % n2) != 0U) {
        return {};
    }
    const uint32_t tileRows = std::min<uint32_t>(kFixedStage2SoaTileCoeff / n2, fullCubeM);
    return BuildRowTilePlan(fullCubeM, tileRows);
}

static RowTilePlan ComputeStage3SoaFusedRowTilePlan(uint64_t ubSize, uint32_t n1, uint32_t n2)
{
    RowTilePlan plan;
    if (n1 == 0U || n2 == 0U) {
        return plan;
    }
    const uint32_t coeffPerLimb = n1 * n2;
    const uint32_t maxTileByUb = static_cast<uint32_t>(ubSize / kStage3FusedUbBytesPerCoeff);
    if (maxTileByUb == 0U) {
        return plan;
    }
    const uint32_t tileAlignCoeff = Lcm(kVecMinAlignCoeff, std::max<uint32_t>(1U, n2));
    uint32_t tileCoeff = AlignDown(std::min<uint32_t>(coeffPerLimb, maxTileByUb), tileAlignCoeff);
    if (tileCoeff == 0U) {
        tileCoeff = (coeffPerLimb >= n2) ? n2 : coeffPerLimb;
    }
    uint32_t tileRows = std::max<uint32_t>(1U, tileCoeff / n2);
    tileRows = std::min<uint32_t>(tileRows, n1);
    if (tileRows == 0U) {
        return plan;
    }
    const uint32_t fullTileCount = n1 / tileRows;
    const uint32_t tailRows = n1 % tileRows;
    plan.fullTileCount = fullTileCount;
    plan.tileRows = tileRows;
    plan.lastTileRows = (tailRows == 0U) ? tileRows : tailRows;
    plan.tilesPerLimb = fullTileCount + ((tailRows == 0U) ? 0U : 1U);
    return plan;
}

static RowTilePlan ComputeFixedPipelineRowTilePlan(uint32_t n1, uint32_t n2)
{
    if (n1 == 0U || n2 == 0U || (kFixedStage1SoaTileLength % n2) != 0U) {
        return {};
    }
    const uint32_t tileRows = std::min<uint32_t>(kFixedStage1SoaTileLength / n2, n1);
    return BuildRowTilePlan(n1, tileRows);
}

static RowTilePlan ComputeStage4Mm2CubeSoaRowTilePlan(uint32_t n1, uint32_t cubeN)
{
    if (n1 == 0U || cubeN == 0U || (kFixedStage4Mm2CubeSoaTileCoeff % cubeN) != 0U) {
        return {};
    }
    const uint32_t tileRows = std::min<uint32_t>(kFixedStage4Mm2CubeSoaTileCoeff / cubeN, n1);
    return BuildRowTilePlan(n1, tileRows);
}

static RowTilePlan ComputeStage5SoaRowTilePlan(uint64_t ubSize, uint32_t n1, uint32_t n2)
{
    if (n1 == 0U || n2 == 0U || (kFixedStage5SoaTileCoeff % n2) != 0U) {
        return {};
    }
    const uint64_t usableUb = (ubSize > kStage5UbReserveBytes) ? (ubSize - kStage5UbReserveBytes) : ubSize;
    const uint64_t perRowBytes =
        static_cast<uint64_t>(n2) * static_cast<uint64_t>(sizeof(int32_t)) * kStage5RowTensorCount;
    const uint64_t fixedBytes = static_cast<uint64_t>(n2) * static_cast<uint64_t>(sizeof(int32_t)) *
                                (kStage5ScratchTensorCount + kStage5RowTensorCount);
    const uint32_t tileRows = std::min<uint32_t>(kFixedStage5SoaTileCoeff / n2, n1);
    if (tileRows == 0U || usableUb < fixedBytes + static_cast<uint64_t>(tileRows) * perRowBytes) {
        return {};
    }
    return BuildRowTilePlan(n1, tileRows);
}

static ge::graphStatus SaveNttTiling(gert::TilingContext* context)
{
    ShapeInfo shape;
    if (!ExtractFiveStageSoaShape(context, shape)) {
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const CoreMemBudget matmulBudget = BuildMatmulBudget(QueryCoreMemBudget(platform));

    const uint32_t limbCount = static_cast<uint32_t>(shape.limbCount);
    const uint32_t n1 = static_cast<uint32_t>(shape.n1);
    const uint32_t n2 = static_cast<uint32_t>(shape.n2);
    const uint32_t coeffPerLimb = n1 * n2;
    const uint32_t totalCoeff = limbCount * coeffPerLimb;
    const uint32_t fixedCoreSetting = GetFixedBatNtt5StageCoreDim();

    const Stage1TilePlan stage1Plan = ComputeTaskDrivenStage1SoaTilePlan(ubSize, coeffPerLimb, n2);
    const RowTilePlan pipelinePlan = ComputeFixedPipelineRowTilePlan(n1, n2);
    const RowTilePlan rawStage3Plan = ComputeStage3SoaFusedRowTilePlan(ubSize, n1, n2);
    const RowTilePlan rawStage5Plan = ComputeStage5SoaRowTilePlan(ubSize, n1, n2);
    const uint32_t closureTaskCount = limbCount;
    const uint32_t globalTileTaskCount = limbCount * pipelinePlan.tilesPerLimb;
    const uint32_t limbCompatibleCoreNum = SelectLimbAlignedCoreNum(platform, limbCount, fixedCoreSetting);
    const uint32_t aivLimit =
        std::max<uint32_t>(1U, std::min<uint32_t>(std::max<uint32_t>(1U, platform.GetCoreNumAiv()), optiling::BAT_NTT_5STAGE_MAX_CORE));
    const uint32_t usedCoreNum = limbCompatibleCoreNum;
    const RowTilePlan stage2Plan = BuildRowTilePlan(n1 * kChunkCount, n1 * kChunkCount);
    const RowTilePlan stage3Plan = pipelinePlan;
    const RowTilePlan stage4Plan = BuildRowTilePlan(n1, n1);
    const RowTilePlan stage5Plan = pipelinePlan;
    if (stage1Plan.tileLength == 0U || stage1Plan.lastTileLength == 0U || stage1Plan.tilesPerLimb == 0U ||
        !IsRowTilePlanValid(stage2Plan) || !IsRowTilePlanValid(stage3Plan) || !IsRowTilePlanValid(stage4Plan) ||
        !IsRowTilePlanValid(stage5Plan)) {
        return ge::GRAPH_FAILED;
    }
    if (!IsRowTilePlanValid(pipelinePlan) || rawStage3Plan.tileRows < pipelinePlan.tileRows ||
        rawStage5Plan.tileRows < pipelinePlan.tileRows) {
        return ge::GRAPH_FAILED;
    }

    std::array<uint16_t, optiling::BAT_NTT_5STAGE_MAX_CORE> coreLimbBegin = {};
    std::array<uint16_t, optiling::BAT_NTT_5STAGE_MAX_CORE> coreLimbCount = {};
    if (!FillCoreRangeArrays(usedCoreNum, limbCount, coreLimbBegin, coreLimbCount)) {
        return ge::GRAPH_FAILED;
    }

    MultiCoreMatmulTiling stage2CubeTiling(platform);
    stage2CubeTiling.SetDim(usedCoreNum);
    stage2CubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    stage2CubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    stage2CubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    stage2CubeTiling.SetBias(false);
    stage2CubeTiling.SetShape(n1 * kChunkCount, n2, n1 * kChunkCount);
    stage2CubeTiling.SetOrgShape(n1 * kChunkCount, n2, n1 * kChunkCount);
    stage2CubeTiling.SetTraverse(MatrixTraverse::FIRSTM);
    stage2CubeTiling.SetFixSplit(-1, -1, -1);
    ApplyMatmulBufferSpace(stage2CubeTiling, matmulBudget);

    MultiCoreMatmulTiling stage4CubeTiling(platform);
    stage4CubeTiling.SetDim(usedCoreNum);
    stage4CubeTiling.SetAType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    stage4CubeTiling.SetBType(TPosition::GM, CubeFormat::ND, DataType::DT_INT8);
    stage4CubeTiling.SetCType(TPosition::GM, CubeFormat::ND, DataType::DT_INT32);
    stage4CubeTiling.SetBias(false);
    stage4CubeTiling.SetShape(n1, n2 * kChunkCount, n2 * kChunkCount);
    stage4CubeTiling.SetOrgShape(n1, n2 * kChunkCount, n2 * kChunkCount);
    stage4CubeTiling.SetTraverse(MatrixTraverse::FIRSTM);
    stage4CubeTiling.SetFixSplit(-1, -1, -1);
    ApplyMatmulBufferSpace(stage4CubeTiling, matmulBudget);

    optiling::NttTilingData tiling;
    if (stage2CubeTiling.GetTiling(tiling.stage2_stage2CubeTilingDesc) == -1) {
        return ge::GRAPH_FAILED;
    }
    if (stage4CubeTiling.GetTiling(tiling.stage4_stage4CubeTilingDesc) == -1) {
        return ge::GRAPH_FAILED;
    }
    SysTilingTempBufSize tmpBufSize1;
    SysTilingTempBufSize tmpBufSize2;
    if (MultiCoreMatmulGetTmpBufSize(tiling.stage2_stage2CubeTilingDesc, tmpBufSize1) == -1) {
        return ge::GRAPH_FAILED;
    }
    if (MultiCoreMatmulGetTmpBufSize(tiling.stage4_stage4CubeTilingDesc, tmpBufSize2) == -1) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t matmulTmpUbSize1 = static_cast<uint32_t>(std::max<int64_t>(tmpBufSize1.ubSize, 0));
    const uint32_t matmulTmpUbSize2 = static_cast<uint32_t>(std::max<int64_t>(tmpBufSize2.ubSize, 0));
    tiling.stage2_stage2CubeTilingDesc.set_usedCoreNum(usedCoreNum);
    tiling.stage2_stage2CubeTilingDesc.set_stepM(1);
    tiling.stage2_stage2CubeTilingDesc.set_stepN(1);
    tiling.stage4_stage4CubeTilingDesc.set_usedCoreNum(usedCoreNum);
    tiling.stage4_stage4CubeTilingDesc.set_stepM(1);
    tiling.stage4_stage4CubeTilingDesc.set_stepN(1);

    tiling.set_limbCount(shape.limbCount);
    tiling.set_n1(shape.n1);
    tiling.set_n2(shape.n2);
    tiling.set_totalCoeff(static_cast<int32_t>(totalCoeff));
    tiling.set_coreCount(static_cast<int32_t>(usedCoreNum));
    tiling.set_closureTaskCount(static_cast<int32_t>(closureTaskCount));
    tiling.set_globalTileTaskCount(static_cast<int32_t>(globalTileTaskCount));
    tiling.set_closureRingSize(0);
    tiling.set_closureSlotCount(0);
    tiling.set_closureSlotBytes(0);
    tiling.set_closureWorkspaceBytes(0);
    tiling.set_closurePublishEpoch(0);
    tiling.set_stage23RingSize(0);
    tiling.set_stage23SlotCount(0);
    tiling.set_stage23SlotBytes(0);
    tiling.set_stage23WorkspaceBytes(0);
    tiling.set_stage23SlotCoeffCount(0);
    tiling.set_stage3SlotCount(0);
    tiling.set_stage3SlotBytes(0);
    tiling.set_stage3WorkspaceBytes(0);
    tiling.set_stage4RingSize(0);
    tiling.set_stage4SlotCount(0);
    tiling.set_stage4SlotBytes(0);
    tiling.set_stage4WorkspaceBytes(0);
    tiling.set_matmulTmpUbSize1(static_cast<int32_t>(matmulTmpUbSize1));
    tiling.set_matmulTmpUbSize2(static_cast<int32_t>(matmulTmpUbSize2));

    tiling.set_stage1_headTileNum(static_cast<int32_t>(stage1Plan.tileNum));
    tiling.set_stage1_headTileLength(static_cast<int32_t>(stage1Plan.tileLength));
    tiling.set_stage1_headLastTileLength(static_cast<int32_t>(stage1Plan.lastTileLength));
    tiling.set_stage1_coeffPerLimb(static_cast<int32_t>(coeffPerLimb));
    tiling.set_stage1_tilesPerLimb(static_cast<int32_t>(stage1Plan.tilesPerLimb));

    tiling.set_stage2_stage2CubeM(static_cast<int32_t>(n1 * kChunkCount));
    tiling.set_stage2_stage2CubeN(shape.n2);
    tiling.set_stage2_stage2CubeK(static_cast<int32_t>(n1 * kChunkCount));
    tiling.set_stage2_rowTileNum(static_cast<int32_t>(stage2Plan.fullTileCount));
    tiling.set_stage2_rowTileRows(static_cast<int32_t>(stage2Plan.tileRows));
    tiling.set_stage2_rowTileLastRows(static_cast<int32_t>(stage2Plan.lastTileRows));
    tiling.set_stage2_rowTilesPerLimb(static_cast<int32_t>(stage2Plan.tilesPerLimb));

    tiling.set_stage3_rowTileNum(static_cast<int32_t>(stage3Plan.fullTileCount));
    tiling.set_stage3_rowTileRows(static_cast<int32_t>(stage3Plan.tileRows));
    tiling.set_stage3_rowTileLastRows(static_cast<int32_t>(stage3Plan.lastTileRows));
    tiling.set_stage3_rowTilesPerLimb(static_cast<int32_t>(stage3Plan.tilesPerLimb));

    tiling.set_stage4_stage4CubeM(static_cast<int32_t>(n1));
    tiling.set_stage4_stage4CubeN(static_cast<int32_t>(n2 * kChunkCount));
    tiling.set_stage4_stage4CubeK(static_cast<int32_t>(n2 * kChunkCount));
    tiling.set_stage4_rowTileNum(static_cast<int32_t>(stage4Plan.fullTileCount));
    tiling.set_stage4_rowTileRows(static_cast<int32_t>(stage4Plan.tileRows));
    tiling.set_stage4_rowTileLastRows(static_cast<int32_t>(stage4Plan.lastTileRows));
    tiling.set_stage4_rowTilesPerLimb(static_cast<int32_t>(stage4Plan.tilesPerLimb));

    tiling.set_stage5_rowTileNum(static_cast<int32_t>(stage5Plan.fullTileCount));
    tiling.set_stage5_rowTileRows(static_cast<int32_t>(stage5Plan.tileRows));
    tiling.set_stage5_rowTileLastRows(static_cast<int32_t>(stage5Plan.lastTileRows));
    tiling.set_stage5_rowTilesPerLimb(static_cast<int32_t>(stage5Plan.tilesPerLimb));
    tiling.set_pipelineTileRows(static_cast<int32_t>(pipelinePlan.tileRows));
    tiling.set_pipelineTileLastRows(static_cast<int32_t>(pipelinePlan.lastTileRows));
    tiling.set_pipelineTilesPerLimb(static_cast<int32_t>(pipelinePlan.tilesPerLimb));

    std::array<uint16_t, optiling::BAT_NTT_5STAGE_MAX_CORE> stage2GlobalTileBegin = {};
    std::array<uint16_t, optiling::BAT_NTT_5STAGE_MAX_CORE> stage2GlobalTileCount = {};
    if (!FillCoreGlobalTileRangeArraysByLimb(
            usedCoreNum, limbCount, pipelinePlan.tilesPerLimb, stage2GlobalTileBegin, stage2GlobalTileCount)) {
        return ge::GRAPH_FAILED;
    }
    tiling.set_stage1_coreClosureBegin(coreLimbBegin.data());
    tiling.set_stage1_coreClosureCount(coreLimbCount.data());
    tiling.set_stage2_coreGlobalTileBegin(stage2GlobalTileBegin.data());
    tiling.set_stage2_coreGlobalTileCount(stage2GlobalTileCount.data());

    const uint64_t workspacePrefixBytes = AlignUp64(
        static_cast<uint64_t>(platform.GetLibApiWorkSpaceSize()) * 16ULL +
            static_cast<uint64_t>(n1) * static_cast<uint64_t>(n2 * kChunkCount) * sizeof(int32_t),
        32ULL);
    // V3 keeps the V2 overlap policy for Boundary-A, but stores only the single logical Stage2 B payload per slot.
    const uint32_t closureRingSize = 2U;
    const uint32_t closureSlotCount = usedCoreNum * closureRingSize;
    const uint64_t closureSlotBytes = AlignUp64(
        static_cast<uint64_t>(coeffPerLimb) * kChunkCount * sizeof(int8_t), 32ULL);
    const uint64_t closureDataBytes = closureSlotBytes * static_cast<uint64_t>(closureSlotCount);
    const uint64_t closureReadyMetaBytes = AlignUp64(static_cast<uint64_t>(closureSlotCount) * sizeof(int32_t), 32ULL);
    const uint64_t closureOwnerMetaBytes = AlignUp64(static_cast<uint64_t>(closureSlotCount) * sizeof(int32_t), 32ULL);
    const uint64_t closureMetaBytes = closureReadyMetaBytes + closureOwnerMetaBytes;
    const uint64_t closureWorkspaceBytes = closureDataBytes + closureMetaBytes;
    const uint32_t stage23RingSize = kStage2ToStage3RingSize;
    const uint32_t stage23SlotCount = usedCoreNum * stage23RingSize;
    const uint32_t stage23SlotCoeffCount = std::max<uint32_t>(pipelinePlan.tileRows, pipelinePlan.lastTileRows) * n2;
    const uint64_t stage23SlotBytes = AlignUp64(
        static_cast<uint64_t>(stage23SlotCoeffCount) * kChunkCount * sizeof(int32_t), 32ULL);
    const uint64_t stage23WorkspaceBytes = stage23SlotBytes * static_cast<uint64_t>(stage23SlotCount);
    const uint32_t stage3SlotCount = usedCoreNum;
    const uint32_t stage3SlotRows = n1;
    const uint64_t stage3SlotBytes = AlignUp64(
        static_cast<uint64_t>(stage3SlotRows) * static_cast<uint64_t>(n2) * kChunkCount * sizeof(int8_t), 32ULL);
    const uint64_t stage3WorkspaceBytes = stage3SlotBytes * static_cast<uint64_t>(stage3SlotCount);
    const uint32_t stage4RingSize = 1U;
    const uint32_t stage4SlotCount = usedCoreNum * stage4RingSize;
    const uint32_t stage4SlotRows = n1;
    const uint64_t stage4SlotBytes = AlignUp64(
        static_cast<uint64_t>(stage4SlotRows) * static_cast<uint64_t>(n2) * kChunkCount * sizeof(int32_t), 32ULL);
    const uint64_t stage4WorkspaceBytes = stage4SlotBytes * static_cast<uint64_t>(stage4SlotCount);
    const uint64_t steadyWorkspaceBytes = stage23WorkspaceBytes + stage3WorkspaceBytes + stage4WorkspaceBytes;
    tiling.set_closureRingSize(static_cast<int32_t>(closureRingSize));
    tiling.set_closureSlotCount(static_cast<int32_t>(closureSlotCount));
    tiling.set_closureSlotBytes(static_cast<int32_t>(closureSlotBytes));
    tiling.set_closureWorkspaceBytes(static_cast<int32_t>(closureWorkspaceBytes));
    tiling.set_closurePublishEpoch(NextClosurePublishEpoch());
    tiling.set_stage23RingSize(static_cast<int32_t>(stage23RingSize));
    tiling.set_stage23SlotCount(static_cast<int32_t>(stage23SlotCount));
    tiling.set_stage23SlotBytes(static_cast<int32_t>(stage23SlotBytes));
    tiling.set_stage23WorkspaceBytes(static_cast<int32_t>(stage23WorkspaceBytes));
    tiling.set_stage23SlotCoeffCount(static_cast<int32_t>(stage23SlotCoeffCount));
    tiling.set_stage3SlotCount(static_cast<int32_t>(stage3SlotCount));
    tiling.set_stage3SlotBytes(static_cast<int32_t>(stage3SlotBytes));
    tiling.set_stage3WorkspaceBytes(static_cast<int32_t>(stage3WorkspaceBytes));
    tiling.set_stage4RingSize(static_cast<int32_t>(stage4RingSize));
    tiling.set_stage4SlotCount(static_cast<int32_t>(stage4SlotCount));
    tiling.set_stage4SlotBytes(static_cast<int32_t>(stage4SlotBytes));
    tiling.set_stage4WorkspaceBytes(static_cast<int32_t>(stage4WorkspaceBytes));

    context->SetTilingKey(kOpBatNtt5StageTileV3);
    context->SetBlockDim(usedCoreNum);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = static_cast<size_t>(workspacePrefixBytes + closureWorkspaceBytes + steadyWorkspaceBytes);

    std::fprintf(stderr,
                 "[NTT tiling] op=%d L=%d N1=%d N2=%d closureTasks=%u globalTileTasks=%u closureRing=%u closureSlots=%u closureSlotBytes=%u stage23Ring=%u stage23Slots=%u stage23SlotBytes=%u stage3Slots=%u stage3SlotBytes=%u stage4Ring=%u stage4Slots=%u stage4SlotBytes=%u closureWs=%llu steadyWs=%llu prefixWs=%llu usedCore=%u aivLimit=%u fixedCore=%u coeff=%u stage1Tile=%u pipelineRows=%u stage2CubeM=%u stage4CubeM=%u tmpUb=(%u,%u) ws=%zu\n",
                 kOpBatNtt5StageTileV3,
                 shape.limbCount,
                 shape.n1,
                 shape.n2,
                 closureTaskCount,
                 globalTileTaskCount,
                  closureRingSize,
                  closureSlotCount,
                  static_cast<uint32_t>(closureSlotBytes),
                  stage23RingSize,
                  stage23SlotCount,
                  static_cast<uint32_t>(stage23SlotBytes),
                  stage3SlotCount,
                  static_cast<uint32_t>(stage3SlotBytes),
                  stage4RingSize,
                  stage4SlotCount,
                  static_cast<uint32_t>(stage4SlotBytes),
                 static_cast<unsigned long long>(closureWorkspaceBytes),
                 static_cast<unsigned long long>(steadyWorkspaceBytes),
                 static_cast<unsigned long long>(workspacePrefixBytes),
                 usedCoreNum,
                 aivLimit,
                 fixedCoreSetting,
                 totalCoeff,
                 stage1Plan.tileLength,
                 pipelinePlan.tileRows,
                 static_cast<uint32_t>(n1 * kChunkCount),
                 n1,
                 matmulTmpUbSize1,
                 matmulTmpUbSize2,
                 workspace[0]);
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace optiling {
static ge::graphStatus NttTilingFunc(gert::TilingContext* context)
{
    return SaveNttTiling(context);
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeNtt(gert::InferShapeContext* context)
{
    const gert::Shape* x = context->GetInputShape(0);
    if (x == nullptr || x->GetDimNum() != 3) {
        return GRAPH_FAILED;
    }
    gert::Shape* y = context->GetOutputShape(0);
    y->SetDimNum(2);
    y->SetDim(0, x->GetDim(0));
    y->SetDim(1, x->GetDim(1) * x->GetDim(2));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeI32Ntt(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class NTT : public OpDef {
public:
    explicit NTT(const char* name) : OpDef(name)
    {
        this->Input("a_grid").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w1_soa").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w2_all").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("qs_tensor").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q_mu_tensor").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("w3_mm2_mat_soa").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("stage5_out").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeNtt).SetInferDataType(ge::InferDataTypeI32Ntt);
        this->AICore().SetTiling(optiling::NttTilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(NTT);
} // namespace ops
