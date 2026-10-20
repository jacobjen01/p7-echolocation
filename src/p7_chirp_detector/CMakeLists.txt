cmake_minimum_required(VERSION 3.8)
project(p7_chirp_detector)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()
# The signal processing is ~10x slower without optimisation
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(p7_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3 REQUIRED IMPORTED_TARGET fftw3)

# Signal processing without ROS (like the Python package p7_ping_detector)
add_library(chirp_dsp STATIC
  src/clock_fit.cpp
  src/detection_csv.cpp
  src/detector_config.cpp
  src/matched_filter.cpp
  src/ping_detector.cpp
  src/sos_filter.cpp
  src/wav_reader.cpp
)
target_include_directories(chirp_dsp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(chirp_dsp PUBLIC PkgConfig::FFTW3 yaml-cpp::yaml-cpp)

# The ROS 2 node
add_executable(chirp_detector src/chirp_detector_node.cpp)
target_link_libraries(chirp_detector
  chirp_dsp
  ament_index_cpp::ament_index_cpp
  rclcpp::rclcpp
  ${p7_interfaces_TARGETS}
)

# Offline tool: WAV files -> detections.csv (no ROS)
add_executable(detect_wav src/detect_wav.cpp)
target_link_libraries(detect_wav chirp_dsp ament_index_cpp::ament_index_cpp)

install(TARGETS chirp_detector detect_wav DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/compare_detections.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # no copyright headers in this project (same as the other packages):
  # skip that check, and run cpplint without its copyright rule
  list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_copyright ament_cmake_cpplint)
  ament_lint_auto_find_test_dependencies()
  find_package(ament_cmake_cpplint REQUIRED)
  ament_cpplint(FILTERS "-legal/copyright")

  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_chirp_dsp
    test/test_clock_fit.cpp
    test/test_event_grouper.cpp
    test/test_matched_filter.cpp
    test/test_ping_detector.cpp
    test/test_sos_filter.cpp
    TIMEOUT 300
  )
  target_link_libraries(test_chirp_dsp chirp_dsp)
  # the template + config of p7_ping_detector, and the recordings (tests skip if missing)
  target_compile_definitions(test_chirp_dsp PRIVATE
    P7_PING_DETECTOR_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../p7_ping_detector"
    P7_REPO_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../..")
endif()

ament_package()
