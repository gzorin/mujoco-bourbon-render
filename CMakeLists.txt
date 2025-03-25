cmake_minimum_required(VERSION 3.23)

project(MujocoBourbonRender)

enable_language(C)
enable_language(CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)

find_package(mujoco REQUIRED CONFIG)
find_package(Bourbon REQUIRED CONFIG)

add_subdirectory(src/bourbonrender)