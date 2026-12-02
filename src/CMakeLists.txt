idf_component_register(
    SRCS
        "main.cpp"
        "i2c_bus.cpp"
        "power_monitor.cpp"
        "camera.cpp"
        "model.cpp"
        "status_led.cpp"
        "baseline_model_data.cpp"
    INCLUDE_DIRS "../include"
    REQUIRES
        esp32-camera
        esp_driver_gpio
        esp_driver_i2c
        led_strip
        esp_timer
        esp-tflite-micro
)
