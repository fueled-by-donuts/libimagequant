
#ifndef VITER_H
#define VITER_H

// Spread memory touched by different threads at least 64B apart which I assume is the cache line size. This should avoid memory write contention.
#define VITER_CACHE_LINE_GAP ((64+sizeof(viter_state)-1)/sizeof(viter_state))

typedef struct {
    double a, r, g, b, total;
} viter_state;

inline static void viter_update_color(const f_pixel acolor, const float value, const colormap *map, unsigned int match, const unsigned int thread, viter_state average_color[])
{
    match += thread * (VITER_CACHE_LINE_GAP+map->colors);
#if USE_SSE2
    const __m128 px = _mm_mul_ps(_mm_loadu_ps((const float*)&acolor), _mm_set1_ps(value));
    double *const ar = &average_color[match].a, *const gb = &average_color[match].g;
    _mm_storeu_pd(ar, _mm_add_pd(_mm_loadu_pd(ar), _mm_cvtps_pd(px)));
    _mm_storeu_pd(gb, _mm_add_pd(_mm_loadu_pd(gb), _mm_cvtps_pd(_mm_movehl_ps(px, px))));
#else
    average_color[match].a += acolor.a * value;
    average_color[match].r += acolor.r * value;
    average_color[match].g += acolor.g * value;
    average_color[match].b += acolor.b * value;
#endif
    average_color[match].total += value;
}

typedef void (*viter_callback)(hist_item *item, float diff);

LIQ_PRIVATE void viter_init(const colormap *map, const unsigned int max_threads, viter_state state[]);
LIQ_PRIVATE void viter_finalize(colormap *map, const unsigned int max_threads, const viter_state state[]);
LIQ_PRIVATE double viter_do_iteration(histogram *hist, colormap *const map, const float min_opaque_val, viter_callback callback, const bool fast_palette);

#endif
