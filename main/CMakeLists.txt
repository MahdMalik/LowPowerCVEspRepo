idf_component_register(
    SRCS "main.cpp" "baseline_model_data.cpp"
    INCLUDE_DIRS "."
    REQUIRES
        esp32-camera
        esp_driver_gpio
        esp_driver_i2c
        led_strip
        esp_timer
        esp-tflite-micro
)