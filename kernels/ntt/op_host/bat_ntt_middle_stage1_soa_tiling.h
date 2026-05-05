#ifndef BAT_NTT_MIDDLE_STAGE1_SOA_TILING_H
#define BAT_NTT_MIDDLE_STAGE1_SOA_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
constexpr uint32_t BAT_NTT_MIDDLE_STAGE1_SOA_MAX_CORE = 256;

BEGIN_TILING_DATA_DEF(BatNttMiddleStage1SoaTilingData)
TILING_DATA_FIELD_DEF(int32_t, limbCount);
TILING_DATA_FIELD_DEF(int32_t, n2);
TILING_DATA_FIELD_DEF(int32_t, n1);
TILING_DATA_FIELD_DEF(int32_t, totalCoeff);
TILING_DATA_FIELD_DEF(int32_t, headTileNum);
TILING_DATA_FIELD_DEF(int32_t, headTileLength);
TILING_DATA_FIELD_DEF(int32_t, headLastTileLength);
TILING_DATA_FIELD_DEF(int32_t, coeffPerLimb);
TILING_DATA_FIELD_DEF(int32_t, tilesPerLimb);
TILING_DATA_FIELD_DEF(int32_t, coreCount);
TILING_DATA_FIELD_DEF_ARR(int32_t, BAT_NTT_MIDDLE_STAGE1_SOA_MAX_CORE, coreLimbBegin);
TILING_DATA_FIELD_DEF_ARR(int32_t, BAT_NTT_MIDDLE_STAGE1_SOA_MAX_CORE, coreLimbCount);
TILING_DATA_FIELD_DEF(int32_t, opType);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatNttMiddleStage1SoaLimb, BatNttMiddleStage1SoaTilingData)
REGISTER_TILING_DATA_CLASS(BatNttMiddleStage1SoaTile, BatNttMiddleStage1SoaTilingData)
} // namespace optiling

#endif
