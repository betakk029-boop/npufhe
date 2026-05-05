
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(SubModTilingData1)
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

BEGIN_TILING_DATA_DEF(SubModTilingData2)
  TILING_DATA_FIELD_DEF(int32_t, groupNum);
  TILING_DATA_FIELD_DEF(int32_t, groupLength);
  TILING_DATA_FIELD_DEF(int32_t, headCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, headCoreGroupNum);
  TILING_DATA_FIELD_DEF(int32_t, tailCoreNum);
  TILING_DATA_FIELD_DEF(int32_t, tailCoreGroupNum);
  
  TILING_DATA_FIELD_DEF(int32_t, tileNum);
  TILING_DATA_FIELD_DEF(int32_t, tileLength);
  TILING_DATA_FIELD_DEF(int32_t, lastTileLength);
  TILING_DATA_FIELD_DEF(int32_t, invalidLength);
  TILING_DATA_FIELD_DEF(int32_t, resTileNum);
  TILING_DATA_FIELD_DEF(int32_t, invalidLenPerResTile);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SubMod, SubModTilingData1)
REGISTER_TILING_DATA_CLASS(SubMod_1, SubModTilingData2)
}
