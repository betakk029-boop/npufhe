#include "register/tilingdata_base.h"

namespace optiling {
constexpr uint32_t AUTO_OP_MAX_RNS = 256;

BEGIN_TILING_DATA_DEF(AutoOpTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, numRns);
  TILING_DATA_FIELD_DEF(uint32_t, polyDegree);
  TILING_DATA_FIELD_DEF(uint32_t, headCoreNum);
  TILING_DATA_FIELD_DEF(uint32_t, headCoreRows);
  TILING_DATA_FIELD_DEF(uint32_t, tailCoreNum);
  TILING_DATA_FIELD_DEF(uint32_t, tailCoreRows);
  TILING_DATA_FIELD_DEF(uint32_t, bodyLength);
  TILING_DATA_FIELD_DEF(uint32_t, prefixBodyLength);
  TILING_DATA_FIELD_DEF(uint32_t, tileNum);
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);
  TILING_DATA_FIELD_DEF(uint32_t, lastTileLength);
  TILING_DATA_FIELD_DEF(uint32_t, hasHeadElement);
  TILING_DATA_FIELD_DEF_ARR(int32_t, AUTO_OP_MAX_RNS, qArray);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AutoOp, AutoOpTilingData)
}  // namespace optiling
