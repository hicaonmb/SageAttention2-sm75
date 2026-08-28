// MSVC / CUDA 13 (EDG) compatibility shim. Must be included FIRST in every
// translation unit of this project, before any torch or CUDA header.
//
// Reasons:
// 1) Recent PyTorch c10/util/StringUtil.h uses clang builtins
//    __builtin_FILE()/__builtin_FUNCTION()/__builtin_LINE() as default
//    arguments. MSVC/cl and CUDA's EDG device frontend do not provide them,
//    which breaks parsing. Map them to the standard equivalents.
// 2) CUDA 13's CCCL headers #error out when the MSVC traditional
//    preprocessor is used; the documented workaround is to define
//    CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING. Defining it here
//    (before any CUDA header is parsed) works for both the host and the
//    device frontend, unlike command-line -D flags which nvcc mangles.
#if defined(_MSC_VER) || defined(__CUDACC__)
#ifndef __builtin_FILE
// __FUNCTION__ is a reserved identifier in these pre-MS-extensions contexts
// and cannot be used in default arguments; "" keeps the code well-formed.
#define __builtin_FILE() __FILE__
#define __builtin_FUNCTION() ""
#define __builtin_LINE() __LINE__
#endif
#ifndef CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#define CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING
#endif
#endif
