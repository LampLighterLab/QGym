cmake_minimum_required(VERSION 3.16...3.24)
project(go2_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

include(FetchContent)
set(BUILD_SHARED_LIBS OFF)
set(ENABLE_SSL OFF CACHE BOOL "" FORCE)
set(ENABLE_SECURITY OFF CACHE BOOL "" FORCE)
FetchContent_Declare(cyclonedds
  GIT_REPOSITORY https://github.com/eclipse-cyclonedds/cyclonedds.git
  GIT_TAG 9995905bce6c4cf9f740d6438bbf7fcfd1c83dfd) # 0.10.2, the version on the robot

if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
  set(ORT_PLATFORM linux-aarch64)
  set(ORT_SHA256 81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939)
else()
  set(ORT_PLATFORM linux-x64)
  set(ORT_SHA256 bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503)
endif()
FetchContent_Declare(onnxruntime
  URL https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-${ORT_PLATFORM}-1.32.0.tgz
  URL_HASH SHA256=${ORT_SHA256})
FetchContent_MakeAvailable(cyclonedds onnxruntime)

add_library(onnxruntime SHARED IMPORTED)
set_target_properties(onnxruntime PROPERTIES
  IMPORTED_LOCATION ${onnxruntime_SOURCE_DIR}/lib/libonnxruntime.so
  INTERFACE_INCLUDE_DIRECTORIES ${onnxruntime_SOURCE_DIR}/include)

find_package(Threads REQUIRED)
idlc_generate(TARGET go2_messages FILES idl/unitree_go.idl idl/unitree_api.idl)

add_library(go2 STATIC
  src/controller.cpp src/log.cpp src/policy.cpp src/robot.cpp src/service.cpp)
target_include_directories(go2 PUBLIC src)
target_compile_options(go2 PRIVATE -Wall -Wextra)
target_link_libraries(go2 PUBLIC go2_messages CycloneDDS::ddsc onnxruntime Threads::Threads)

add_executable(go2d src/go2d.cpp)
target_link_libraries(go2d PRIVATE go2)
add_executable(go2ctl src/go2ctl.cpp)
target_link_libraries(go2ctl PRIVATE go2)

enable_testing()
set(TINY_POLICY ${CMAKE_CURRENT_SOURCE_DIR}/tests/tiny_policy.onnx)
foreach(name controller log policy)
  add_executable(test_${name} tests/test_${name}.cpp)
  target_link_libraries(test_${name} PRIVATE go2)
  add_test(NAME ${name} COMMAND test_${name} ${TINY_POLICY})
endforeach()
add_executable(test_loopback tests/test_loopback.cpp tests/fake_robot.cpp)
target_link_libraries(test_loopback PRIVATE go2)
add_test(NAME loopback COMMAND test_loopback $<TARGET_FILE:go2d> ${TINY_POLICY})
