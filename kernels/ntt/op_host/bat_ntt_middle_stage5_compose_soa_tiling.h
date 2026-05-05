#ifndef BAT_NTT_MIDDLE_STAGE5_COMPOSE_SOA_TILING_H
#define BAT_NTT_MIDDLE_STAGE5_COMPOSE_SOA_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
constexpr uint32_t BAT_NTT_MIDDLE_STAGE5_SOA_MAX_CORE = 256;

BEGIN_TILING_DATA_DEF(BatNttMiddleStage5ComposeSoaTilingData)
TILING_DATA_FIELD_DEF(int32_t, limbCount);
TILING_DATA_FIELD_DEF(int32_t, n2);
TILING_DATA_FIELD_DEF(int32_t, n1);
TILING_DATA_FIELD_DEF(int32_t, totalCoeff);
TILING_DATA_FIELD_DEF(int32_t, coeffPerLimb);
TILING_DATA_FIELD_DEF(int32_t, coreCount);
TILING_DATA_FIELD_DEF_ARR(int32_t, BAT_NTT_MIDDLE_STAGE5_SOA_MAX_CORE, coreTaskBegin);
TILING_DATA_FIELD_DEF_ARR(int32_t, BAT_NTT_MIDDLE_STAGE5_SOA_MAX_CORE, coreTaskCount);
TILING_DATA_FIELD_DEF(int32_t, rowTileNum);
TILING_DATA_FIELD_DEF(int32_t, rowTileRows);
TILING_DATA_FIELD_DEF(int32_t, rowTileLastRows);
TILING_DATA_FIELD_DEF(int32_t, rowTilesPerLimb);
TILING_DATA_FIELD_DEF(int32_t, opType);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BatNttMiddleStage5ComposeSoaLimb, BatNttMiddleStage5ComposeSoaTilingData)
REGISTER_TILING_DATA_CLASS(BatNttMiddleStage5ComposeSoaTile, BatNttMiddleStage5ComposeSoaTilingData)
} // namespace optiling

#endif
