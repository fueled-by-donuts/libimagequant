#include "libimagequant.h"
#include "pam.h"
#include "nearest.h"
#include "mempool.h"
#include <stdlib.h>
#include <string.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

/*
 The match is defined by the list of heads (vantage points). If the guess is closer than half of the distance to its nearest
 other color, the guess is the match. Otherwise it's the closest candidate of the first head that has the color within its radius.
 A head doesn't have all colors of the palette, so in rare cases the match is not the closest color of the palette.

 Walking the heads is slow, so it's done only as the last resort (nearest_search_heads()). First, nearest_search_certain() looks
 for the closest color of the palette, and checks if it's certain that the heads would give the same answer. It usually needs only
 the 8 palette entries that are the closest to the guess.

 All limits used for that come from one inequality. sqrt(colordifference()) is a distance (it's the length of
 difference of vectors (r, g, b, r-a, g-a, b-a)), so for any three colors:

     diff(x,z) <= (sqrt(diff(x,y)) + sqrt(diff(y,z)))^2 <= 2*(diff(x,y) + diff(y,z))

 Rounding: let u = 2^-24. In colordifference_ch() black = x-y has error of at most u*|black|, and white = black+alphas has error
 of at most u*(|black| + |alphas| + |white|) <= 2u*(|black| + |white|), because |alphas| <= |black| + |white|. Together that's
 at most 3u of the length of (black, white), so 6u of its square. Squaring and three additions add 4u. That's less than 12u of
 relative error in any colordifference(), with u^2 terms included. No limit below adds up more than 5 such errors,
 and SAFE makes the limits smaller by 256u, so a color that's within the calculated limit is really within the limit.
 Two limits are differences, but the subtracted part is at most half of the other one, so they still have more margin than error.

 The error isn't relative when squares underflow (1e-38), so limits lower than TINY are not used.
 */
#define SAFE (1.f - 1.f/65536.f)
#define TINY 1e-30f

struct sorttmp {
    float radius;
    unsigned int index;
};

// 8 palette entries. Unused ones have unused_color, which is infinitely far from everything.
struct color8 {
    float a[8], r[8], g[8], b[8];
} SSE_ALIGN;

// palette entries closest to one of the entries (which is always the first one)
struct neighbors {
    struct color8 colors;
    // if differences of the first and the best of these colors add up to less than this,
    // then there's no better color in the rest of the palette
    float reach;
    unsigned char index[8];
};

struct head {
    // colors less than radius away from vantage_point color will have best match in candidates
    f_pixel vantage_point;
    float radius;
    unsigned int num_candidates;
    unsigned char *candidates_index;
};

struct nearest_map {
    const colormap *map;
    float nearest_other_color_dist[256];
    // if a color is closer than this to the palette entry, then every head that can be used for that color has the entry
    float head_has_color_dist[256];
    struct neighbors *neighbors;
    struct color8 *colors;
    mempool mempool;
    struct head heads[];
};

static const f_pixel unused_color = {.a = 0, .r = INFINITY, .g = INFINITY, .b = INFINITY};

static int compareradius(const void *ap, const void *bp)
{
    float a = ((const struct sorttmp*)ap)->radius;
    float b = ((const struct sorttmp*)bp)->radius;
    return a > b ? 1 : (a < b ? -1 : 0);
}

ALWAYS_INLINE static unsigned int lowest_bit(const unsigned int mask);
inline static unsigned int lowest_bit(const unsigned int mask)
{
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanForward(&bit, mask);
    return bit;
#elif defined(__GNUC__) && !defined(__TINYC__)
    return __builtin_ctz(mask);
#else
    unsigned int bit = 0;
    while(!(mask & (1u << bit))) bit++;
    return bit;
#endif
}

/*
 closest_of_8() finds the lowest difference in 8 colors, and returns bitmask of colors that are that close, give or take a rounding error.
 all_differences() calculates differences of all colors, rounded up to 8.
 find_best() returns index of the lowest difference, or -1 if there are more that are that low, give or take a rounding error.

 Vector versions do the same operations as colordifference(), including the order of additions. A compiler that fuses
 multiplication with addition may round them differently, so nothing here relies on the results being the same.
 */
#if USE_SSE
typedef struct {
    __m128 a, r, g, b;
} color_sse;

ALWAYS_INLINE static color_sse to_color_sse(const f_pixel *px);
inline static color_sse to_color_sse(const f_pixel *px)
{
    return (color_sse){_mm_set1_ps(px->a), _mm_set1_ps(px->r), _mm_set1_ps(px->g), _mm_set1_ps(px->b)};
}

ALWAYS_INLINE static __m128 difference_ch_sse(const __m128 x, const float y[], const __m128 alphas);
inline static __m128 difference_ch_sse(const __m128 x, const float y[], const __m128 alphas)
{
    const __m128 black = _mm_sub_ps(x, _mm_loadu_ps(y)), white = _mm_add_ps(black, alphas);
    return _mm_add_ps(_mm_mul_ps(white, white), _mm_mul_ps(black, black));
}

/* colors i to i+3 */
ALWAYS_INLINE static __m128 differences_sse(const color_sse px, const struct color8 *c, const unsigned int i);
inline static __m128 differences_sse(const color_sse px, const struct color8 *c, const unsigned int i)
{
    const __m128 alphas = _mm_sub_ps(_mm_loadu_ps(&c->a[i]), px.a);
    const __m128 r = difference_ch_sse(px.r, &c->r[i], alphas);
    const __m128 g = difference_ch_sse(px.g, &c->g[i], alphas);
    const __m128 b = difference_ch_sse(px.b, &c->b[i], alphas);
#if defined(__SSE4_1__)
    return _mm_add_ps(r, _mm_add_ps(g, b));
#else
    return _mm_add_ps(g, _mm_add_ps(r, b));
#endif
}

ALWAYS_INLINE static __m128 lowest_sse(__m128 diffs);
inline static __m128 lowest_sse(__m128 diffs)
{
    diffs = _mm_min_ps(diffs, _mm_shuffle_ps(diffs, diffs, _MM_SHUFFLE(1,0,3,2)));
    return _mm_min_ps(diffs, _mm_shuffle_ps(diffs, diffs, _MM_SHUFFLE(2,3,0,1)));
}

ALWAYS_INLINE static unsigned int closest_of_8(const f_pixel *px, const struct color8 *c, float *first_diff, float *best_diff);
inline static unsigned int closest_of_8(const f_pixel *px, const struct color8 *c, float *first_diff, float *best_diff)
{
    const color_sse vpx = to_color_sse(px);
    const __m128 lo = differences_sse(vpx, c, 0), hi = differences_sse(vpx, c, 4);
    const __m128 best = lowest_sse(_mm_min_ps(lo, hi));
    const __m128 limit = _mm_mul_ps(best, _mm_set1_ps(1.f/SAFE));
    *first_diff = _mm_cvtss_f32(lo);
    *best_diff = _mm_cvtss_f32(best);
    return _mm_movemask_ps(_mm_cmple_ps(lo, limit)) | _mm_movemask_ps(_mm_cmple_ps(hi, limit)) << 4;
}

static void all_differences(const f_pixel *px, const struct color8 c[], const unsigned int num_colors, float diffs[])
{
    const color_sse vpx = to_color_sse(px);
    for(unsigned int i=0; i < num_colors; i += 8) {
        _mm_storeu_ps(&diffs[i], differences_sse(vpx, &c[i/8], 0));
        _mm_storeu_ps(&diffs[i+4], differences_sse(vpx, &c[i/8], 4));
    }
}

static int find_best(const float diffs[], const unsigned int num_colors, float *best)
{
    __m128 vbest = _mm_set1_ps(INFINITY);
    for(unsigned int i=0; i < num_colors; i += 8) {
        vbest = _mm_min_ps(vbest, _mm_min_ps(_mm_loadu_ps(&diffs[i]), _mm_loadu_ps(&diffs[i+4])));
    }
    vbest = lowest_sse(vbest);
    *best = _mm_cvtss_f32(vbest);
    const __m128 limit = _mm_mul_ps(vbest, _mm_set1_ps(1.f/SAFE));

    int found = -1;
    for(unsigned int i=0; i < num_colors; i += 8) {
        const unsigned int mask = _mm_movemask_ps(_mm_cmple_ps(_mm_loadu_ps(&diffs[i]), limit)) | _mm_movemask_ps(_mm_cmple_ps(_mm_loadu_ps(&diffs[i+4]), limit)) << 4;
        if (mask) {
            if (found >= 0 || (mask & (mask-1))) return -1;
            found = i + lowest_bit(mask);
        }
    }
    return found;
}
#else
static void all_differences(const f_pixel *px, const struct color8 c[], const unsigned int num_colors, float diffs[])
{
    for(unsigned int i=0; i < num_colors; i += 8) {
        for(unsigned int j=0; j < 8; j++) {
            const struct color8 *c8 = &c[i/8];
            const f_pixel color = {.a = c8->a[j], .r = c8->r[j], .g = c8->g[j], .b = c8->b[j]};
            diffs[i+j] = color.r < INFINITY ? colordifference(*px, color) : INFINITY;
        }
    }
}

static int find_best(const float diffs[], const unsigned int num_colors, float *best)
{
    unsigned int found = 0, num_within = 0;
    for(unsigned int i=1; i < num_colors; i++) {
        if (diffs[i] < diffs[found]) found = i;
    }
    *best = diffs[found];
    for(unsigned int i=0; i < num_colors; i++) {
        num_within += diffs[i] <= *best * (1.f/SAFE);
    }
    return num_within == 1 ? (int)found : -1;
}

inline static unsigned int closest_of_8(const f_pixel *px, const struct color8 *c, float *first_diff, float *best_diff)
{
    float diffs[8], best;
    all_differences(px, c, 8, diffs);
    find_best(diffs, 8, &best);

    unsigned int mask = 0;
    for(unsigned int i=0; i < 8; i++) {
        mask |= (diffs[i] <= best * (1.f/SAFE)) << i;
    }
    *first_diff = diffs[0];
    *best_diff = best;
    return mask;
}
#endif

static void set_color(struct color8 c[], const unsigned int i, const f_pixel px)
{
    c[i/8].a[i%8] = px.a;
    c[i/8].r[i%8] = px.r;
    c[i/8].g[i%8] = px.g;
    c[i/8].b[i%8] = px.b;
}

/* Finds num_sorted lowest radii, in order. Radii must be positive, and at least that many finite, or all NaN. Equal ones are in order of the index. */
static void sort_closest(const float radii[], const unsigned int num_radii, struct sorttmp sorted[], const unsigned int num_sorted, float *limit_hint)
{
    // Looks for a limit that leaves only a few too many radii to sort. Bits of positive floats are ordered the same as floats.
    union {float f; unsigned int bits;} limit = {.f = *limit_hint}, infinity = {.f = INFINITY};
    unsigned int too_low = 0, high_enough = infinity.bits-1, step = 1<<22;
    while(too_low < high_enough) {
        unsigned int num_within = 0;
        for(unsigned int i=0; i < num_radii; i++) {
            num_within += radii[i] <= limit.f;
        }
        if (num_within >= num_sorted) {
            high_enough = limit.bits;
            if (num_within <= num_sorted + num_sorted/2) break;
            limit.bits -= MIN(step, (high_enough - too_low + 1)/2);
        } else {
            too_low = limit.bits+1;
            limit.bits += MIN(step, (high_enough - too_low)/2 + 1);
        }
        if (step < 1<<30) step *= 2;
    }
    limit.bits = high_enough;
    *limit_hint = limit.f;

    unsigned int num_within = 0;
    unsigned char within[256];
    for(unsigned int i=0; i < num_radii; i++) {
        within[num_within] = i;
        num_within += radii[i] <= limit.f;
    }
    if (num_within < num_sorted) {
        // radii are NaN, which can't be sorted
        for(unsigned int i=0; i < num_sorted; i++) {
            sorted[i] = (struct sorttmp){.radius = radii[i], .index = i};
        }
        return;
    }

    for(unsigned int i=0; i < num_within; i++) {
        const struct sorttmp color = {.radius = radii[within[i]], .index = within[i]};
        unsigned int j = MIN(i, num_sorted);
        for(; j > 0 && sorted[j-1].radius > color.radius; j--) {
            if (j < num_sorted) sorted[j] = sorted[j-1];
        }
        if (j < num_sorted) sorted[j] = color;
    }
}

static void init_neighbors(struct nearest_map *centroids, const unsigned int i, float *limit_hint)
{
    const colormap *map = centroids->map;
    struct neighbors *near = &centroids->neighbors[i];

    float diffs[256];
    all_differences(&map->palette[i].acolor, centroids->colors, map->colors, diffs);
    diffs[i] = INFINITY; // it's always first

    struct sorttmp others[8];
    const unsigned int num_others = MIN(8, map->colors-1);
    if (num_others) sort_closest(diffs, map->colors, others, num_others, limit_hint);

    set_color(&near->colors, 0, map->palette[i].acolor);
    near->index[0] = i;
    for(unsigned int j=1; j < 8; j++) {
        const bool used = j <= num_others;
        set_color(&near->colors, j, used ? map->palette[others[j-1].index].acolor : unused_color);
        near->index[j] = used ? others[j-1].index : i;
    }

    const float nearest_other = num_others ? MIN(others[0].radius, (float)MAX_DIFF) : MAX_DIFF;
    centroids->nearest_other_color_dist[i] = nearest_other / 4.f; // half of squared distance

    // Any color c that isn't in the list has diff(first,c) >= radius of the first color that didn't fit, and if c was as good
    // as the best one, it'd be diff(first,c) <= 2*(diff(first,px) + diff(px,best)).
    near->reach = num_others >= 8 ? others[8-1].radius/2.f * SAFE : INFINITY;
}

static struct head build_head(struct nearest_map *centroids, f_pixel px, unsigned int num_candidates, const bool is_last, const float error_margin, bool skip_index[], unsigned int *skipped)
{
    const colormap *map = centroids->map;
    float radii[256];
    all_differences(&px, centroids->colors, map->colors, radii);

    unsigned int colorsused=0;
    for(unsigned int i=0; i < map->colors; i++) {
        if (skip_index[i]) radii[i] = INFINITY; // colors in skip_index have been eliminated already in previous heads
        else colorsused++;
    }
    num_candidates = MIN(colorsused, num_candidates);

    struct sorttmp colors[256];
    bool sorted = num_candidates > 0 && num_candidates < 64;
    if (sorted) {
        // one more than needed, to know if there's a choice which color is the last one
        const unsigned int num_sorted = MIN(colorsused, num_candidates+1);
        float limit_hint = 0.1f;
        sort_closest(radii, map->colors, colors, num_sorted, &limit_hint);
        for(unsigned int i=1; i < num_sorted; i++) {
            if (colors[i-1].radius == colors[i].radius) sorted = false; // the order is up to qsort()
        }
    }
    if (!sorted) {
        colorsused=0;
        for(unsigned int i=0; i < map->colors; i++) {
            if (skip_index[i]) continue;
            colors[colorsused].index = i;
            colors[colorsused].radius = radii[i];
            colorsused++;
        }
        qsort(colors, colorsused, sizeof(colors[0]), compareradius);
    }
    assert(colorsused < 2 || colors[0].radius <= colors[1].radius); // closest first

    struct head h = {
        .candidates_index = mempool_alloc(&centroids->mempool, num_candidates * sizeof(h.candidates_index[0]), 0),
        .vantage_point = px,
        .num_candidates = num_candidates,
    };
    if (!num_candidates) {
        return h;
    }
    for(unsigned int i=0; i < num_candidates; i++) {
        h.candidates_index[i] = colors[i].index;
        radii[colors[i].index] = INFINITY;
    }
    // if all colors within this radius are included in candidates, then there cannot be any other better match
    // farther away from the vantage point than half of the radius. Due to alpha channel must assume pessimistic radius.
    // /4 = half of radius, but radius is squared
    h.radius = is_last ? MAX_DIFF : min_colordifference(px, map->palette[colors[num_candidates-1].index].acolor)/4.0f;

    float *const head_has_color_dist = centroids->head_has_color_dist;
    for(unsigned int i=0; i < num_candidates; i++) {
        // divide again as that's matching certain subset within radius-limited subset
        // - 1/256 is a tolerance for miscalculation (seems like colordifference isn't exact)
        if (colors[i].radius < h.radius/4.f - error_margin) {
            const unsigned int index = colors[i].index;
            skip_index[index]=true;
            (*skipped)++;

            // next heads don't have this color, but they're used only when diff(vantage_point,px) > radius,
            // and diff(vantage_point,px) <= 2*(diff(vantage_point,color) + diff(px,color))
            const float dist = (h.radius/2.f - colors[i].radius) * SAFE;
            head_has_color_dist[index] = MIN(head_has_color_dist[index], dist);
        }
    }

    // this head doesn't have remaining colors, but it's used only when diff(vantage_point,px) <= radius,
    // and diff(vantage_point,color) <= 2*(diff(vantage_point,px) + diff(px,color))
    for(unsigned int i=0; i < map->colors; i++) {
        const float dist = (radii[i]/2.f - h.radius) * SAFE;
        head_has_color_dist[i] = MIN(head_has_color_dist[i], dist);
    }
    return h;
}

static colormap *get_subset_palette(const colormap *map)
{
    if (map->subset_palette) {
        return map->subset_palette;
    }

    unsigned int subset_size = (map->colors+3)/4;
    colormap *subset_palette = pam_colormap(subset_size, map->malloc, map->free);

    for(unsigned int i=0; i < subset_size; i++) {
        subset_palette->palette[i] = map->palette[i];
    }

    return subset_palette;
}

/* finds the match by definition */
NEVER_INLINE static unsigned int nearest_search_heads(const struct nearest_map *centroids, const f_pixel *px, const unsigned int likely_colormap_index, float *diff)
{
    const float guess_diff = colordifference(centroids->map->palette[likely_colormap_index].acolor, *px);
    if (guess_diff < centroids->nearest_other_color_dist[likely_colormap_index]) {
        if (diff) *diff = guess_diff;
        return likely_colormap_index;
    }

    float diffs[256];
    all_differences(px, centroids->colors, centroids->map->colors, diffs);

    const struct head *const heads = centroids->heads;
    for(unsigned int i=0; /* last head will always be selected */ ; i++) {
        float vantage_point_dist = colordifference(*px, heads[i].vantage_point);

        if (vantage_point_dist <= heads[i].radius) {
            assert(heads[i].num_candidates);
            unsigned int ind=0;
            float dist = diffs[heads[i].candidates_index[0]];

            for(unsigned int j=1; j < heads[i].num_candidates; j++) {
                float newdist = diffs[heads[i].candidates_index[j]];

                if (newdist < dist) {
                    dist = newdist;
                    ind = j;
                }
            }
            if (diff) *diff = dist;
            return heads[i].candidates_index[ind];
        }
    }
}

NEVER_INLINE static int nearest_search_all(const struct nearest_map *centroids, const f_pixel *px, float *diff)
{
    float diffs[256], best;
    all_differences(px, centroids->colors, centroids->map->colors, diffs);
    const int match = find_best(diffs, centroids->map->colors, &best);
    if (match < 0 || best >= centroids->head_has_color_dist[match]) {
        return -1;
    }
    if (diff) *diff = best;
    return match;
}

/*
 Returns the closest color of the palette if it's certain that nearest_search_heads() would return it for any likely_colormap_index, or -1.
 That's the case when:

 - it's closer than all other colors by more than a rounding error, so no other color can be closer than its nearest_other_color_dist,
 - every head that can be used for the px has it.
 */
ALWAYS_INLINE static int nearest_search_certain(const struct nearest_map *centroids, const f_pixel *px, const unsigned int likely_colormap_index, float *diff);
inline static int nearest_search_certain(const struct nearest_map *centroids, const f_pixel *px, const unsigned int likely_colormap_index, float *diff)
{
    unsigned int guess = likely_colormap_index;
    for(unsigned int tries=0; tries < 4; tries++) {
        const struct neighbors *near = &centroids->neighbors[guess];
        float guess_diff, best_diff;
        const unsigned int mask = closest_of_8(px, &near->colors, &guess_diff, &best_diff);
        // the mask is 0 only if the px is NaN. Usually the guess is right (saying so explicitly lets the CPU go on without waiting for the result)
        const unsigned int match = mask == 1 ? guess : near->index[lowest_bit(mask | 1<<7)];

        if (!(mask & (mask-1)) && guess_diff + best_diff < near->reach && best_diff < centroids->head_has_color_dist[match]) {
            if (diff) *diff = best_diff;
            return match;
        }
        if (match == guess) break;
        guess = match; // the best of neighbors is a better guess
    }
    return nearest_search_all(centroids, px, diff);
}

LIQ_PRIVATE unsigned int nearest_search(const struct nearest_map *centroids, const f_pixel *px, int likely_colormap_index, const float min_opaque_val, float *diff)
{
    assert(likely_colormap_index < centroids->map->colors);
    const int match = nearest_search_certain(centroids, px, likely_colormap_index, diff);
    return match >= 0 ? match : nearest_search_heads(centroids, px, likely_colormap_index, diff);
}

/* Same as nearest_search(), but remembers matches of the colors. The memo is for one nearest_map and one thread, and may be NULL. */
LIQ_PRIVATE unsigned int nearest_search_memo(const struct nearest_map *centroids, nearest_memo memo[], const f_pixel *px, int likely_colormap_index, const float min_opaque_val, float *diff)
{
    if (!memo) return nearest_search(centroids, px, likely_colormap_index, min_opaque_val, diff);

    unsigned int bits[4];
    memcpy(bits, px, sizeof(bits));
    const unsigned int hash = (bits[0] ^ bits[1]*2654435761U ^ bits[2]*2246822519U ^ bits[3]*3266489917U) * 668265263U;
    nearest_memo *const m = &memo[hash / (0xFFFFFFFFU/NEAREST_MEMO_SIZE+1)];

    if (!is_same_color(&m->color, px)) {
        const int match = nearest_search_certain(centroids, px, likely_colormap_index, diff);
        if (match < 0) {
            return nearest_search_heads(centroids, px, likely_colormap_index, diff);
        }
        *m = (nearest_memo){.color = *px, .diff = *diff, .match = match};
    }
    *diff = m->diff;
    return m->match;
}

LIQ_PRIVATE void nearest_memo_init(nearest_memo memo[], const unsigned int num_memos)
{
    for(unsigned int i=0; i < num_memos * NEAREST_MEMO_SIZE; i++) {
        memo[i].color = (f_pixel){-1.f,-1.f,-1.f,-1.f}; // not a color
    }
}

LIQ_PRIVATE struct nearest_map *nearest_init(const colormap *map, bool fast)
{
    colormap *subset_palette = get_subset_palette(map);
    const unsigned int num_vantage_points = map->colors > 16 ? MIN(map->colors/(fast ? 4 : 3), subset_palette->colors) : 0;
    const unsigned long heads_size = sizeof(struct head) * (num_vantage_points+1); // +1 is fallback head

    const unsigned int colors_size = sizeof(struct color8) * ((map->colors+7)/8);
    const unsigned int neighbors_size = sizeof(struct neighbors) * map->colors;
    const unsigned long mempool_size = colors_size + neighbors_size + subset_palette->colors * map->colors/5 + (1<<14);
    mempool m = NULL;
    struct nearest_map *centroids = mempool_create(&m, sizeof(*centroids) + heads_size /* heads array is appended to it */, mempool_size, map->malloc, map->free);
    centroids->mempool = m;
    centroids->map = map;

    assert(map->colors > 0 && map->colors <= 256);
    centroids->colors = mempool_alloc(&centroids->mempool, colors_size, 0);
    for(unsigned int i=0; i < (map->colors+7)/8*8; i++) {
        set_color(centroids->colors, i, i < map->colors ? map->palette[i].acolor : unused_color);
    }

    float limit_hint = 0.1f;
    centroids->neighbors = mempool_alloc(&centroids->mempool, neighbors_size, 0);
    for(unsigned int i=0; i < map->colors; i++) {
        init_neighbors(centroids, i, &limit_hint);
        centroids->head_has_color_dist[i] = MAX_DIFF;
    }

    unsigned int skipped=0;
    bool skip_index[256] = {false};

    // floats and colordifference calculations are not perfect
    const float error_margin = fast ? 0 : 8.f/256.f/256.f;
    unsigned int h=0;
    for(; h < num_vantage_points; h++) {
        unsigned int num_candiadtes = 1+(map->colors - skipped)/((1+num_vantage_points-h)/2);

        centroids->heads[h] = build_head(centroids, subset_palette->palette[h].acolor, num_candiadtes, false, error_margin, skip_index, &skipped);
        if (centroids->heads[h].num_candidates == 0) {
            break;
        }
    }

    // assumption that there is no better color within radius of vantage point color
    // holds true only for colors within convex hull formed by palette colors.
    // The fallback must contain all colors, since there are too many edge cases to cover.
    if (!fast) for(unsigned int j=0; j < map->colors; j++) {
        skip_index[j] = false;
    }

    centroids->heads[h] = build_head(centroids, (f_pixel){0,0,0,0}, map->colors, true, error_margin, skip_index, &skipped);

    bool has_tiny_dist = false;
    for(unsigned int i=0; i < map->colors; i++) {
        if (centroids->nearest_other_color_dist[i] > 0 && centroids->nearest_other_color_dist[i] < TINY) has_tiny_dist = true;
    }
    for(unsigned int i=0; i < map->colors; i++) {
        if (has_tiny_dist || centroids->head_has_color_dist[i] < TINY) centroids->head_has_color_dist[i] = 0; // nothing is certain
        if (centroids->neighbors[i].reach < TINY) centroids->neighbors[i].reach = 0;
    }

    // get_subset_palette could have created a copy
    if (subset_palette != map->subset_palette) {
        pam_freecolormap(subset_palette);
    }

    return centroids;
}

LIQ_PRIVATE void nearest_free(struct nearest_map *centroids)
{
    mempool_destroy(centroids->mempool);
}
