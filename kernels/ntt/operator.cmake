he_register_operator(
    NAME ntt
    HOST_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/ntt.cpp
    OPBUILD_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/ntt.cpp
    KERNEL_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel/ntt.cpp
    KERNEL_FILES
        ntt=${CMAKE_CURRENT_LIST_DIR}/op_kernel/ntt.cpp
    KERNEL_INCLUDE_DIRS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel
    TF_PLUGIN_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/framework/tf_plugin/tensorflow_ntt_plugin.cc
    FRAMEWORK_DIR
        ${CMAKE_SOURCE_DIR}/framework/tf_plugin
)
