#ifndef BAT_NTT_MIDDLE_STAGE4_MM2_CUBE_SOA_KERNEL_TILING_H
#define BAT_NTT_MIDDLE_STAGE4_MM2_CUBE_SOA_KERNEL_TILING_H

#include <cstdint>

#include "lib/matmul_intf.h"

namespace optiling {
constexpr uint32_t BAT_NTT_MIDDLE_STAGE4_SOA_MAX_CORE = 256;

struct BatNttMiddleStage4Mm2CubeSoaTilingData {
    TCubeTiling stage4CubeTilingDesc;
    int32_t limbCount;
    int32_t n2;
    int32_t n1;
    int32_t totalCoeff;
    int32_t coeffPerLimb;
    int32_t coreCount;
    int32_t coreTaskBegin[BAT_NTT_MIDDLE_STAGE4_SOA_MAX_CORE];
    int32_t coreTaskCount[BAT_NTT_MIDDLE_STAGE4_SOA_MAX_CORE];
    int32_t stage4CubeM;
    int32_t stage4CubeN;
    int32_t stage4CubeK;
    int32_t rowTileNum;
    int32_t rowTileRows;
    int32_t rowTileLastRows;
    int32_t rowTilesPerLimb;
    int32_t opType;
};
} // namespace optiling

#endif
