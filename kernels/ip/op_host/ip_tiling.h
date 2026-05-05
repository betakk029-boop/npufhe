#ifndef IP_TILING_H
#define IP_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
constexpr uint32_t IP_MAX_RNS = 256;

BEGIN_TILING_DATA_DEF(IPTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, numRNS);
  TILING_DATA_FIELD_DEF(uint32_t, D);
  TILING_DATA_FIELD_DEF(uint32_t, N);
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
  TILING_DATA_FIELD_DEF(uint32_t, tileLength);
  TILING_DATA_FIELD_DEF_ARR(int32_t, IP_MAX_RNS, qArray);
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(IP, IPTilingData)
}  // namespace optiling

#endif
