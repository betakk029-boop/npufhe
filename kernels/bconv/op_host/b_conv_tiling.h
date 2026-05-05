#ifndef B_CONV_TILING_H
#define B_CONV_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
constexpr int32_t BCONV_MAX_SRC_BASES = 64;
constexpr int32_t BCONV_MAX_DST_BASES = 64;
constexpr int32_t BCONV_MAX_CORE_COUNT = 64;

BEGIN_TILING_DATA_DEF(BConvTilingData)
  TILING_DATA_FIELD_DEF(int32_t, numSrcBases);
  TILING_DATA_FIELD_DEF(int32_t, numDstBases);
  TILING_DATA_FIELD_DEF(int32_t, polyDegree);
  TILING_DATA_FIELD_DEF(int32_t, fixedShift);
  TILING_DATA_FIELD_DEF(int32_t, logicalVecSliceNum);
  TILING_DATA_FIELD_DEF(int32_t, mixBlockDim);
  TILING_DATA_FIELD_DEF(int32_t, coreCount);
  TILING_DATA_FIELD_DEF(int32_t, cubeCoreMDim);
  TILING_DATA_FIELD_DEF(int32_t, cubeCoreNDim);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_SRC_BASES, srcBases);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_DST_BASES, dstBases);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_SRC_BASES, qHatInvModQ);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_SRC_BASES, qHatInvModQShoup);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_SRC_BASES, srcBasesInvFixed);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_DST_BASES, errorCompCoefs);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_DST_BASES, errorCompCoefsShoup);
  TILING_DATA_FIELD_DEF_ARR(int32_t, BCONV_MAX_DST_BASES, mergeBaseShoup);
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, cubeTilingData);
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, padCubeTilingData);
  TILING_DATA_FIELD_DEF(uint32_t, rhsWorkspaceOffsetBytes);
  TILING_DATA_FIELD_DEF(uint32_t, rhsWorkspaceBytes);
  TILING_DATA_FIELD_DEF(uint32_t, vWorkspaceOffsetBytes);
  TILING_DATA_FIELD_DEF(uint32_t, vWorkspaceBytes);
  TILING_DATA_FIELD_DEF(uint32_t, zWorkspaceOffsetBytes);
  TILING_DATA_FIELD_DEF(uint32_t, zWorkspaceBytes);
  TILING_DATA_FIELD_DEF(uint32_t, lhsPadWorkspaceOffsetBytes);
  TILING_DATA_FIELD_DEF(uint32_t, lhsPadWorkspaceBytes);
  TILING_DATA_FIELD_DEF(uint32_t, rhsPadWorkspaceOffsetBytes);
  TILING_DATA_FIELD_DEF(uint32_t, rhsPadWorkspaceBytes);
  TILING_DATA_FIELD_DEF(uint32_t, zPadWorkspaceOffsetBytes);
  TILING_DATA_FIELD_DEF(uint32_t, zPadWorkspaceBytes);
  TILING_DATA_FIELD_DEF(uint32_t, rhsElemCount);
  TILING_DATA_FIELD_DEF(uint32_t, vElemCount);
  TILING_DATA_FIELD_DEF(uint32_t, zElemCount);
  TILING_DATA_FIELD_DEF(uint32_t, cubeM);
  TILING_DATA_FIELD_DEF(uint32_t, cubeN);
  TILING_DATA_FIELD_DEF(uint32_t, cubeK);
  TILING_DATA_FIELD_DEF(uint32_t, cubeSingleN);
  TILING_DATA_FIELD_DEF(uint32_t, matmulTmpUbSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BConv, BConvTilingData)
}  // namespace optiling

#endif
