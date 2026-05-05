he_register_operator(
    NAME sub_mod
    HOST_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/sub_mod.cpp
    OPBUILD_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/sub_mod.cpp
    KERNEL_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel/sub_mod.cpp
    KERNEL_FILES
        sub_mod=${CMAKE_CURRENT_LIST_DIR}/op_kernel/sub_mod.cpp
    KERNEL_INCLUDE_DIRS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel
    TF_PLUGIN_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/framework/tf_plugin/tensorflow_sub_mod_plugin.cc
    FRAMEWORK_DIR
        ${CMAKE_SOURCE_DIR}/framework/tf_plugin
)
