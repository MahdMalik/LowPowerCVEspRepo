#include "msgpack_lite.h"

#include <string.h>

// --------------------------------------------------
// Writer
// --------------------------------------------------

uint8_t *MsgPackWriter::reserve(size_t n)
{
    if (!ok_ || pos_ + n > cap_) {
        ok_ = false;
        return nullptr;
    }
    uint8_t *p = buf_ + pos_;
    pos_ += n;
    return p;
}

void MsgPackWriter::put8(uint8_t v)
{
    if (uint8_t *p = reserve(1)) p[0] = v;
}

void MsgPackWriter::put16(uint16_t v)
{
    if (uint8_t *p = reserve(2)) {
        p[0] = v >> 8;
        p[1] = v;
    }
}

void MsgPackWriter::put32(uint32_t v)
{
    if (uint8_t *p = reserve(4)) {
        p[0] = v >> 24;
        p[1] = v >> 16;
        p[2] = v >> 8;
        p[3] = v;
    }
}

void MsgPackWriter::map(uint32_t n)
{
    if (n < 16)         put8(0x80 | n);                 // fixmap
    else if (n < 65536) { put8(0xde); put16(n); }       // map 16
    else                { put8(0xdf); put32(n); }       // map 32
}

void MsgPackWriter::array(uint32_t n)
{
    if (n < 16)         put8(0x90 | n);                 // fixarray
    else if (n < 65536) { put8(0xdc); put16(n); }       // array 16
    else                { put8(0xdd); put32(n); }       // array 32
}

void MsgPackWriter::str(const char *s)
{
    const uint32_t n = strlen(s);
    if (n < 32)         put8(0xa0 | n);                 // fixstr
    else if (n < 256)   { put8(0xd9); put8(n); }        // str 8
    else if (n < 65536) { put8(0xda); put16(n); }       // str 16
    else                { put8(0xdb); put32(n); }       // str 32
    if (uint8_t *p = reserve(n)) memcpy(p, s, n);
}

void MsgPackWriter::uint(uint32_t v)
{
    if (v < 128)        put8(v);                        // positive fixint
    else if (v < 256)   { put8(0xcc); put8(v); }        // uint 8
    else if (v < 65536) { put8(0xcd); put16(v); }       // uint 16
    else                { put8(0xce); put32(v); }       // uint 32
}

void MsgPackWriter::boolean(bool v)
{
    put8(v ? 0xc3 : 0xc2);
}

void MsgPackWriter::f32(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    put8(0xca);                                         // float 32
    put32(bits);
}

uint8_t *MsgPackWriter::binReserve(uint32_t n)
{
    if (n < 256)        { put8(0xc4); put8(n); }        // bin 8
    else if (n < 65536) { put8(0xc5); put16(n); }       // bin 16
    else                { put8(0xc6); put32(n); }       // bin 32
    return reserve(n);
}

// --------------------------------------------------
// Reader
// --------------------------------------------------

namespace {

struct Reader {
    const uint8_t *p;
    const uint8_t *end;

    bool have(size_t n) const { return (size_t)(end - p) >= n; }

    bool u8(uint32_t *v)  { if (!have(1)) return false; *v = p[0]; p += 1; return true; }
    bool u16(uint32_t *v) { if (!have(2)) return false; *v = (p[0] << 8) | p[1]; p += 2; return true; }
    bool u32(uint32_t *v)
    {
        if (!have(4)) return false;
        *v = ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
        p += 4;
        return true;
    }
    bool skip(size_t n) { if (!have(n)) return false; p += n; return true; }
};

// Reads a map header; false if the next value is not a map.
bool read_map_header(Reader &r, uint32_t *n)
{
    uint32_t tag;
    if (!r.u8(&tag)) return false;
    if ((tag & 0xf0) == 0x80) { *n = tag & 0x0f; return true; }
    if (tag == 0xde) return r.u16(n);
    if (tag == 0xdf) return r.u32(n);
    return false;
}

// Reads a string; false if the next value is not a string.
bool read_str(Reader &r, const char **s, uint32_t *n)
{
    uint32_t tag;
    if (!r.u8(&tag)) return false;
    if ((tag & 0xe0) == 0xa0)  *n = tag & 0x1f;
    else if (tag == 0xd9)      { if (!r.u8(n)) return false; }
    else if (tag == 0xda)      { if (!r.u16(n)) return false; }
    else if (tag == 0xdb)      { if (!r.u32(n)) return false; }
    else return false;
    if (!r.have(*n)) return false;
    *s = (const char *)r.p;
    r.p += *n;
    return true;
}

// Reads an integer that fits in uint32_t; false for anything else.
bool read_uint(Reader &r, uint32_t *v)
{
    uint32_t tag;
    if (!r.u8(&tag)) return false;
    if (tag < 0x80) { *v = tag; return true; }          // positive fixint
    switch (tag) {
    case 0xcc: return r.u8(v);
    case 0xcd: return r.u16(v);
    case 0xce: return r.u32(v);
    case 0xd0: { uint32_t x; if (!r.u8(&x) || (x & 0x80)) return false; *v = x; return true; }
    case 0xd1: { uint32_t x; if (!r.u16(&x) || (x & 0x8000)) return false; *v = x; return true; }
    case 0xd2: { uint32_t x; if (!r.u32(&x) || (x & 0x80000000u)) return false; *v = x; return true; }
    default:   return false;
    }
}

// Skips one value of any type. depth guards against deeply nested input.
bool skip_value(Reader &r, int depth)
{
    if (depth > 8) return false;
    uint32_t tag, n;
    if (!r.u8(&tag)) return false;

    if (tag < 0x80 || tag >= 0xe0) return true;                       // fixints
    if ((tag & 0xf0) == 0x80) { n = (tag & 0x0f) * 2; goto items; }   // fixmap
    if ((tag & 0xf0) == 0x90) { n = tag & 0x0f; goto items; }         // fixarray
    if ((tag & 0xe0) == 0xa0) return r.skip(tag & 0x1f);              // fixstr

    switch (tag) {
    case 0xc0: case 0xc2: case 0xc3: return true;                     // nil, false, true
    case 0xc4: case 0xd9: return r.u8(&n) && r.skip(n);               // bin8 / str8
    case 0xc5: case 0xda: return r.u16(&n) && r.skip(n);              // bin16 / str16
    case 0xc6: case 0xdb: return r.u32(&n) && r.skip(n);              // bin32 / str32
    case 0xc7: return r.u8(&n) && r.skip(1 + n);                      // ext8
    case 0xc8: return r.u16(&n) && r.skip(1 + n);                     // ext16
    case 0xc9: return r.u32(&n) && r.skip(1 + n);                     // ext32
    case 0xca: return r.skip(4);                                      // float32
    case 0xcb: return r.skip(8);                                      // float64
    case 0xcc: case 0xd0: return r.skip(1);
    case 0xcd: case 0xd1: return r.skip(2);
    case 0xce: case 0xd2: return r.skip(4);
    case 0xcf: case 0xd3: return r.skip(8);
    case 0xd4: return r.skip(2);                                      // fixext 1
    case 0xd5: return r.skip(3);
    case 0xd6: return r.skip(5);
    case 0xd7: return r.skip(9);
    case 0xd8: return r.skip(17);
    case 0xdc: if (!r.u16(&n)) return false; goto items;              // array16
    case 0xdd: if (!r.u32(&n)) return false; goto items;              // array32
    case 0xde: if (!r.u16(&n)) return false; n *= 2; goto items;      // map16
    case 0xdf: if (!r.u32(&n)) return false; n *= 2; goto items;      // map32
    default: return false;                                            // 0xc1 is never used
    }

items:
    for (uint32_t i = 0; i < n; i++) {
        if (!skip_value(r, depth + 1)) return false;
    }
    return true;
}

}  // namespace

// Positions r just after `key`'s string in the top-level map; false if missing.
static bool find_key(Reader &r, const char *key)
{
    uint32_t entries;
    if (!read_map_header(r, &entries)) return false;

    const size_t key_len = strlen(key);
    for (uint32_t i = 0; i < entries; i++) {
        const char *k;
        uint32_t k_len;
        if (!read_str(r, &k, &k_len)) return false;   // only string keys are supported
        if (k_len == key_len && memcmp(k, key, key_len) == 0) return true;
        if (!skip_value(r, 0)) return false;
    }
    return false;
}

bool msgpack_map_get_bin(const uint8_t *data, size_t len, const char *key,
                         const uint8_t **out, uint32_t *out_len)
{
    Reader r{data, data + len};
    if (!find_key(r, key)) return false;

    uint32_t tag, n;
    if (!r.u8(&tag)) return false;
    if ((tag & 0xe0) == 0xa0)           n = tag & 0x1f;                       // fixstr
    else if (tag == 0xc4 || tag == 0xd9) { if (!r.u8(&n)) return false; }   // bin8 / str8
    else if (tag == 0xc5 || tag == 0xda) { if (!r.u16(&n)) return false; }  // bin16 / str16
    else if (tag == 0xc6 || tag == 0xdb) { if (!r.u32(&n)) return false; }  // bin32 / str32
    else return false;
    if (!r.have(n)) return false;
    *out = r.p;
    *out_len = n;
    return true;
}

bool msgpack_map_get_uint(const uint8_t *data, size_t len, const char *key, uint32_t *out)
{
    Reader r{data, data + len};
    uint32_t entries;
    if (!read_map_header(r, &entries)) return false;

    const size_t key_len = strlen(key);
    for (uint32_t i = 0; i < entries; i++) {
        const char *k;
        uint32_t k_len;
        if (!read_str(r, &k, &k_len)) return false;   // only string keys are supported

        if (k_len == key_len && memcmp(k, key, key_len) == 0) {
            return read_uint(r, out);
        }
        if (!skip_value(r, 0)) return false;
    }
    return false;
}
