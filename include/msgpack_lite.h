#pragma once

#include <stddef.h>
#include <stdint.h>

// Just enough MessagePack for the website protocol: a writer for the maps the
// ESP32 sends, and a reader that pulls one unsigned integer field out of an
// incoming map. Spec: https://github.com/msgpack/msgpack/blob/master/spec.md
// Multi-byte values are big-endian, as the spec requires.

class MsgPackWriter {
public:
    MsgPackWriter(uint8_t *buf, size_t capacity) : buf_(buf), cap_(capacity) {}

    void map(uint32_t entries);
    void array(uint32_t items);
    void str(const char *s);
    void uint(uint32_t v);
    void f32(float v);
    void boolean(bool v);

    // Writes a bin header for `len` bytes and returns where those bytes go,
    // so the caller can fill them in place (no extra copy). nullptr if full.
    uint8_t *binReserve(uint32_t len);

    bool ok() const { return ok_; }
    size_t size() const { return pos_; }

private:
    uint8_t *reserve(size_t n);
    void put8(uint8_t v);
    void put16(uint16_t v);
    void put32(uint32_t v);

    uint8_t *buf_;
    size_t cap_;
    size_t pos_ = 0;
    bool ok_ = true;
};

// Looks for `key` in the top-level map of `data` and stores its value in *out
// if it is a non-negative integer. Returns false if the data is not a map, the
// key is missing, or the value has another type.
bool msgpack_map_get_uint(const uint8_t *data, size_t len, const char *key, uint32_t *out);

// Same for a bin (or str) value: *out points into `data`, *out_len is its size.
bool msgpack_map_get_bin(const uint8_t *data, size_t len, const char *key,
                         const uint8_t **out, uint32_t *out_len);
