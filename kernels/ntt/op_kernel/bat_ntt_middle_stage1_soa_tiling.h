#ifndef BAT_NTT_MIDDLE_STAGE1_SOA_KERNEL_TILING_H
#define BAT_NTT_MIDDLE_STAGE1_SOA_KERNEL_TILING_H

#include <cstdint>

namespace optiling {
constexpr uint32_t BAT_NTT_MIDDLE_STAGE1_SOA_MAX_CORE = 256;

struct BatNttMiddleStage1SoaTilingData {
    int32_t limbCount;
    int32_t n2;
    int32_t n1;
    int32_t totalCoeff;
    int32_t headTileNum;
    int32_t headTileLength;
    int32_t headLastTileLength;
    int32_t coeffPerLimb;
    int32_t tilesPerLimb;
    int32_t coreCount;
    int32_t coreLimbBegin[BAT_NTT_MIDDLE_STAGE1_SOA_MAX_CORE];
    int32_t coreLimbCount[BAT_NTT_MIDDLE_STAGE1_SOA_MAX_CORE];
    int32_t opType;
};
} // namespace optiling

#endif
