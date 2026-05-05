he_register_operator(
    NAME mul_mod_shoup
    HOST_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/mul_mod_shoup.cpp
    OPBUILD_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_host/mul_mod_shoup.cpp
    KERNEL_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel/mul_mod_shoup.cpp
    KERNEL_FILES
        mul_mod_shoup=${CMAKE_CURRENT_LIST_DIR}/op_kernel/mul_mod_shoup.cpp
    KERNEL_INCLUDE_DIRS
        ${CMAKE_CURRENT_LIST_DIR}/op_kernel
    TF_PLUGIN_SRCS
        ${CMAKE_CURRENT_LIST_DIR}/framework/tf_plugin/tensorflow_mul_mod_shoup_plugin.cc
    FRAMEWORK_DIR
        ${CMAKE_SOURCE_DIR}/framework/tf_plugin
)
