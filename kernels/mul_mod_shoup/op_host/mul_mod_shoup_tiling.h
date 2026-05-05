
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MulModShoupTilingData)
  TILING_DATA_FIELD_DEF(int32_t, W);
  TILING_DATA_FIELD_DEF(int32_t, Wprime);
  TILING_DATA_FIELD_DEF(int32_t, q);
  TILING_DATA_FIELD_DEF(int32_t, headCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, headCoreLength);
  TILING_DATA_FIELD_DEF(int32_t, tailCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, tailCoreLength);
  TILING_DATA_FIELD_DEF(int32_t, headTileNum);
  TILING_DATA_FIELD_DEF(int32_t, headTileLength);
  TILING_DATA_FIELD_DEF(int32_t, headLastTileLength);
  TILING_DATA_FIELD_DEF(int32_t, tailTileNum);
  TILING_DATA_FIELD_DEF(int32_t, tailTileLength);
  TILING_DATA_FIELD_DEF(int32_t, tailLastTileLength);
  TILING_DATA_FIELD_DEF(int32_t, lastValidCoreId);
  TILING_DATA_FIELD_DEF(int32_t, resInvalidLength);
  TILING_DATA_FIELD_DEF(int32_t, resTileNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MulModShoup, MulModShoupTilingData)
}
