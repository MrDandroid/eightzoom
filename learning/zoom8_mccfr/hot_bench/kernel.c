#include "v7_bench_abi.h"
#include <limits.h>

_Static_assert(sizeof(void *) == 8, "64-bit target required");
_Static_assert(sizeof(V7Op) == 24 && offsetof(V7Op, delta) == 20, "wrong operation ABI");
_Static_assert(sizeof(V7Answer) == 16 && sizeof(V7Hit) == 16, "wrong output ABI");
_Static_assert(sizeof(V7Api) == 56 && offsetof(V7Api, cas) == 48, "wrong host ABI");
_Static_assert(sizeof(V7Descriptor) == 104 && offsetof(V7Descriptor, run) == 96,
               "wrong descriptor ABI");

#if defined(EZ_CANDIDATE)
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
static uint64_t home_slot(uint64_t key, uint64_t capacity) {
    uint64_t high;
    (void)_umul128(key, capacity, &high);
    return high;
}
#elif defined(__SIZEOF_INT128__)
static uint64_t home_slot(uint64_t key, uint64_t capacity) {
    return (uint64_t)(((__uint128_t)key * capacity) >> 64);
}
#else
#error "This candidate needs a 64x64 multiply-high implementation."
#endif

static int32_t find_hit(const V7Api *api, uint64_t key, uint64_t tag, V7Hit *out) {
    if (key == 0 || api->capacity == 0) return 0;
    uint64_t pos = home_slot(key, api->capacity);
    for (uint64_t visited = 0; visited < api->capacity; ++visited) {
        uint64_t stored_key, stored_tag;
        int32_t occupied = api->entry(api->ctx, pos, &stored_key, &stored_tag, out);
        if (occupied <= 0) return occupied;
        if (stored_key == key && stored_tag == tag) return 1;
        if (++pos == api->capacity) pos = 0;
    }
    return 0;
}

static int32_t update_cell(const V7Api *api, uint64_t cell, int32_t delta) {
    int32_t observed;
    if (api->read_cell(api->ctx, cell, &observed) != 0) return -1;
    for (;;) {
        int64_t next = (int64_t)observed + delta;
        if (next < V7_BENCH_REGRET_FLOOR) next = V7_BENCH_REGRET_FLOOR;
        if (next > INT32_MAX) next = INT32_MAX;
        int32_t status = api->cas(api->ctx, cell, &observed, (int32_t)next);
        if (status == 1) return 0;
        if (status != 0) return -1;
    }
}
#else
static int32_t find_hit(const V7Api *api, uint64_t key, uint64_t tag, V7Hit *out) {
    return api->lookup(api->ctx, key, tag, out);
}

static int32_t update_cell(const V7Api *api, uint64_t cell, int32_t delta) {
    return api->add(api->ctx, cell, delta);
}
#endif

static int32_t V7_CALL run_batch(const V7Api *api, const V7Op *ops,
                                  V7Answer *answers, size_t count) {
    if (api == NULL || (count != 0 && (ops == NULL || answers == NULL))) return -1;
    for (size_t i = 0; i < count; ++i) {
        const V7Op *op = ops + i;
        V7Hit hit;
        int32_t found = find_hit(api, op->key, op->tag, &hit);
        if (found < 0) return found;
        if (found == 0) {
            answers[i].offset = UINT64_MAX;
            answers[i].actions = 0;
            answers[i].with_avg = 0;
            continue;
        }
        if (found != 1 || hit.offset >= (UINT64_C(1) << 46) || hit.actions == 0
                || hit.with_avg > 1) return -2;
        answers[i].offset = hit.offset;
        answers[i].actions = hit.actions;
        answers[i].with_avg = hit.with_avg;
        if (op->delta != 0) {
            if (op->action >= hit.actions) return -3;
#if defined(EZ_WRONG_UPDATE)
            /* Negative control: correct lookup output, incorrect cell content. */
            int32_t status = update_cell(api, hit.offset + op->action, 0);
#else
            int32_t status = update_cell(api, hit.offset + op->action, op->delta);
#endif
            if (status != 0) return status;
        }
    }
#if defined(EZ_WRONG_RESULT)
    if (count != 0) answers[0].offset ^= UINT64_C(1);
#endif
#if defined(EZ_LATE_ERROR)
    if (count > 512) answers[count-1].offset ^= UINT64_C(1);
#endif
    return 0;
}

#if defined(EZ_LATE_ERROR)
#define KERNEL_NAME "late-error"
#elif defined(EZ_CANDIDATE)
#define KERNEL_NAME "linear-probe-cas"
#else
#define KERNEL_NAME "native-lookup-add"
#endif
#if defined(EZ_BAD_ABI)
#define ABI_FIELD (V7_BENCH_ABI + 1)
#else
#define ABI_FIELD V7_BENCH_ABI
#endif
#if defined(EZ_BAD_LAYOUT)
#define LAYOUT_FIELD (V7_PACKED_TABLE_LAYOUT + 1)
#else
#define LAYOUT_FIELD V7_PACKED_TABLE_LAYOUT
#endif
#if defined(EZ_BAD_SIZE)
#define API_SIZE_FIELD (sizeof(V7Api) - 8)
#else
#define API_SIZE_FIELD sizeof(V7Api)
#endif

V7_EXPORT const V7Descriptor *V7_CALL v7_bench_kernel_v1(void) {
    static const V7Descriptor info = {
        ABI_FIELD, sizeof(V7Descriptor), API_SIZE_FIELD, sizeof(V7Op), sizeof(V7Answer),
        sizeof(V7Hit), LAYOUT_FIELD, 0, KERNEL_NAME, run_batch
    };
    return &info;
}
