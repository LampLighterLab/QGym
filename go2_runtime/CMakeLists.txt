cmake_minimum_required(VERSION 3.16)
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
FetchContent_MakeAvailable(cyclonedds)

find_package(Threads REQUIRED)
idlc_generate(TARGET go2_messages FILES idl/unitree_go.idl idl/unitree_api.idl)

add_library(go2 STATIC src/controller.cpp src/robot.cpp src/service.cpp)
target_include_directories(go2 PUBLIC src)
target_compile_options(go2 PRIVATE -Wall -Wextra)
target_link_libraries(go2 PUBLIC go2_messages CycloneDDS::ddsc Threads::Threads)

add_executable(go2d src/go2d.cpp)
target_link_libraries(go2d PRIVATE go2)
add_executable(go2ctl src/go2ctl.cpp)
target_link_libraries(go2ctl PRIVATE go2)

enable_testing()
add_executable(test_controller tests/test_controller.cpp)
target_link_libraries(test_controller PRIVATE go2)
add_test(NAME controller COMMAND test_controller)
add_executable(test_loopback tests/test_loopback.cpp tests/fake_robot.cpp)
target_link_libraries(test_loopback PRIVATE go2)
add_test(NAME loopback COMMAND test_loopback $<TARGET_FILE:go2d>)
