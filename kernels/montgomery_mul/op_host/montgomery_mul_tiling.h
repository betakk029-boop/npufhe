#ifndef MONTGOMERY_MUL_TILING_H
#define MONTGOMERY_MUL_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MontgomeryMulTilingData)
  TILING_DATA_FIELD_DEF(int32_t, L);
  TILING_DATA_FIELD_DEF(int32_t, N);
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

REGISTER_TILING_DATA_CLASS(MontgomeryMul, MontgomeryMulTilingData)
}  // namespace optiling

#endif
