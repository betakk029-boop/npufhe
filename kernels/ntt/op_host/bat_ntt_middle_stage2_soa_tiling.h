#ifndef BAT_NTT_MIDDLE_STAGE2_SOA_TILING_H
#define BAT_NTT_MIDDLE_STAGE2_SOA_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
constexpr uint32_t BAT_NTT_MIDDLE_STAGE2_SOA_MAX_CORE = 256;

BEGIN_TILING_DATA_DEF(BatNttMiddleStage2SoaTilingData)
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, stage2CubeTilingDesc);
TILING_DATA_FIELD_DEF(int32_t, limbCount);
TILING_DATA_FIELD_DEF(int32_t, n2);
TILING_DATA_FIELD_DEF(int32_t, n1);
TILING_DATA_FIELD_DEF(int32_t, totalCoeff);
TILING_DATA_FIELD_DEF(int32_t, coeffPerLimb);
TILING_DATA_FIELD_DEF(int32_t, coreCount);
TILING_DATA_FIELD_DEF_ARR(int32_t, BAT_NTT_MIDDLE_STAGE2_SOA_MAX_CORE, coreTaskBegin);
TILING_DATA_FIELD_DEF_ARR(int32_t, BAT_NTT_MIDDLE_STAGE2_SOA_MAX_CORE, coreTaskCount);
TILING_DATA_FIELD_DEF(int32_t, stage2CubeM);
TILING_DATA_FIELD_DEF(int32_t, stage2CubeN);
TILING_DATA_FIELD_DEF(int32_t, stage2CubeK);
TILING_DATA_FIELD_DEF(int32_t, rowTileNum);
TILING_DATA_FIELD_DEF(int32_t, rowTileRows);
TILING_DATA_FIELD_DEF(int32_t, rowTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, rowTilesPerLimb);
TILING_DATA_FIELD_DEF(int32_t, opType);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatNttMiddleStage2SoaLimb, BatNttMiddleStage2SoaTilingData)
REGISTER_TILING_DATA_CLASS(BatNttMiddleStage2SoaTile, BatNttMiddleStage2SoaTilingData)
} // namespace optiling

#endif
