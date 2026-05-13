cmake_minimum_required(VERSION 3.18)
project(DehazGPU LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ── CUDA (optional) ──────────────────────────────────────────────────────────
include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    add_definitions(-DHAVE_CUDA)
    message(STATUS "CUDA compiler: ${CMAKE_CUDA_COMPILER}")
endif()

# ── OpenCV ───────────────────────────────────────────────────────────────────
find_package(OpenCV 4.5 REQUIRED)
message(STATUS "OpenCV: ${OpenCV_VERSION} at ${OpenCV_DIR}")

# ── OpenCL ───────────────────────────────────────────────────────────────────
find_package(OpenCL QUIET)
if(OpenCL_FOUND)
    add_definitions(-DHAVE_OPENCL)
    message(STATUS "OpenCL: ${OpenCL_VERSION_STRING}")
else()
    message(STATUS "OpenCL not found — OCL backend disabled")
endif()

# ── Sources ──────────────────────────────────────────────────────────────────
set(CORE_SRC
    src/main.cpp
    src/dehazer.cpp
    src/fusion.cpp
    src/metrics.cpp
)

if(CMAKE_CUDA_COMPILER)
    list(APPEND CORE_SRC cuda/cuda_dehazer.cu)
endif()

if(OpenCL_FOUND)
    list(APPEND CORE_SRC opencl/ocl_dehazer.cpp)
endif()

add_executable(dehaze ${CORE_SRC})

target_include_directories(dehaze PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/cuda
    ${CMAKE_SOURCE_DIR}/opencl
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(dehaze PRIVATE ${OpenCV_LIBS})

if(OpenCL_FOUND)
    target_include_directories(dehaze PRIVATE ${OpenCL_INCLUDE_DIRS})
    target_link_libraries(dehaze PRIVATE ${OpenCL_LIBRARIES})
endif()

# ── CUDA flags ───────────────────────────────────────────────────────────────
if(CMAKE_CUDA_COMPILER)
    set_target_properties(dehaze PROPERTIES
        CUDA_ARCHITECTURES "70;75;80;86;89"
        CUDA_SEPARABLE_COMPILATION ON
    )
    target_compile_options(dehaze PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-Xcompiler=-Wall>
    )
endif()

# ── CXX flags ────────────────────────────────────────────────────────────────
target_compile_options(dehaze PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra>
)

# Copy OpenCL kernel sources to build directory
if(OpenCL_FOUND)
    add_custom_command(TARGET dehaze POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            ${CMAKE_SOURCE_DIR}/opencl/kernels
            $<TARGET_FILE_DIR:dehaze>/kernels
        COMMENT "Copying OpenCL kernels → build dir"
    )
endif()
