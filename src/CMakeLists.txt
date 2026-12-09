idf_component_register(
    SRCS
        "main.cpp"
        "i2c_bus.cpp"
        "power_monitor.cpp"
        "camera.cpp"
        "model.cpp"
        "status_led.cpp"
        "wifi_connection.cpp"
        "msgpack_lite.cpp"
        "message_handler.cpp"
        "logger.cpp"
        "baseline_model_int8_data.cpp"
    INCLUDE_DIRS "../include"
    REQUIRES
        esp32-camera
        esp_driver_gpio
        esp_driver_i2c
        led_strip
        esp_timer
        esp-tflite-micro
        esp_wifi
        esp_netif
        esp_event
        esp_http_server
        nvs_flash
)

# Wi-Fi networks to join, read at BUILD time from the website's .env.local so
# the SSIDs and passwords live in one gitignored file:
#   WIFI_SSID_1=dubai             WIFI_PASSWORD_1=...
#   WIFI_SSID_2=RobotNet-Legacy   WIFI_PASSWORD_2=...
# Override the path with: idf.py -DESP_ENV_FILE=C:/path/to/file build
# If the file has no WIFI_SSID_* lines, include/wifi_secrets.h is used instead.
# Values can't contain ';' (CMake treats it as a list separator).
idf_build_get_property(project_dir PROJECT_DIR)
if(NOT DEFINED ESP_ENV_FILE)
    set(ESP_ENV_FILE "${project_dir}/../LowPowerCVWebsite/.env.local")
endif()
if(EXISTS "${ESP_ENV_FILE}")
    # Re-run CMake (and rebuild) whenever the file changes.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ESP_ENV_FILE}")
    file(STRINGS "${ESP_ENV_FILE}" env_lines)
    set(wifi_from_env FALSE)
    foreach(line IN LISTS env_lines)
        foreach(n 1 2)
            foreach(kind SSID PASSWORD)
                if(line MATCHES "^[ \t]*WIFI_${kind}_${n}[ \t]*=[ \t]*\"?([^\"\r]*)\"?[ \t]*$")
                    target_compile_definitions(${COMPONENT_LIB} PRIVATE
                        "WIFI_STA_${kind}_${n}=\"${CMAKE_MATCH_1}\"")
                    if(kind STREQUAL "SSID")
                        set(wifi_from_env TRUE)
                    endif()
                endif()
            endforeach()
        endforeach()
    endforeach()
    if(wifi_from_env)
        target_compile_definitions(${COMPONENT_LIB} PRIVATE WIFI_FROM_ENV=1)
        message(STATUS "Wi-Fi networks read from ${ESP_ENV_FILE}")
    endif()
endif()
