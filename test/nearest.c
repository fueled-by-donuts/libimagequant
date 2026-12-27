/*
 Checks that nearest_search() gives exactly the same match and difference as the simple search it has to be equivalent to,
 which is included here. Compiled together with nearest.c to have access to private functions.

 test_nearest [number of palettes] [seed]
 */
#include "../nearest.c"
#include <stdio.h>
#include <stdint.h>

/* the reference */
struct ref_sorttmp {
    float radius;
    unsigned int index;
};

struct ref_head {
    // colors less than radius away from vantage_point color will have best match in candidates
    f_pixel vantage_point;
    float radius;
    unsigned int num_candidates;
    f_pixel *candidates_color;
    unsigned short *candidates_index;
};

struct ref_nearest_map {
    const colormap *map;
    float nearest_other_color_dist[256];
    mempool mempool;
    struct ref_head heads[];
};

static float ref_distance_from_nearest_other_color(const colormap *map, const unsigned int i)
{
    float second_best=MAX_DIFF;
    for(unsigned int j=0; j < map->colors; j++) {
        if (i == j) continue;
        float diff = colordifference(map->palette[i].acolor, map->palette[j].acolor);
        if (diff <= second_best) {
            second_best = diff;
        }
    }
    return second_best;
}

static int ref_compareradius(const void *ap, const void *bp)
{
    float a = ((const struct ref_sorttmp*)ap)->radius;
    float b = ((const struct ref_sorttmp*)bp)->radius;
    return a > b ? 1 : (a < b ? -1 : 0);
}

static struct ref_head ref_build_head(f_pixel px, const colormap *map, unsigned int num_candidates, mempool *m, float error_margin, bool skip_index[], unsigned int *skipped)
{
    struct ref_sorttmp *colors = alloca(sizeof(struct ref_sorttmp) * map->colors);
    unsigned int colorsused=0;

    for(unsigned int i=0; i < map->colors; i++) {
        if (skip_index[i]) continue; // colors in skip_index have been eliminated already in previous heads
        colors[colorsused].index = i;
        colors[colorsused].radius = colordifference(px, map->palette[i].acolor);
        colorsused++;
    }

    qsort(colors, colorsused, sizeof(colors[0]), ref_compareradius);
    assert(colorsused < 2 || colors[0].radius <= colors[1].radius); // closest first

    num_candidates = MIN(colorsused, num_candidates);

    struct ref_head h = {
        .candidates_color = mempool_alloc(m, num_candidates * sizeof(h.candidates_color[0]), 0),
        .candidates_index = mempool_alloc(m, num_candidates * sizeof(h.candidates_index[0]), 0),
        .vantage_point = px,
        .num_candidates = num_candidates,
    };
    for(unsigned int i=0; i < num_candidates; i++) {
        h.candidates_color[i] = map->palette[colors[i].index].acolor;
        h.candidates_index[i] = colors[i].index;
    }
    // if all colors within this radius are included in candidates, then there cannot be any other better match
    // farther away from the vantage point than half of the radius. Due to alpha channel must assume pessimistic radius.
    h.radius = min_colordifference(px, h.candidates_color[num_candidates-1])/4.0f; // /4 = half of radius, but radius is squared

    for(unsigned int i=0; i < num_candidates; i++) {
        // divide again as that's matching certain subset within radius-limited subset
        // - 1/256 is a tolerance for miscalculation (seems like colordifference isn't exact)
        if (colors[i].radius < h.radius/4.f - error_margin) {
            skip_index[colors[i].index]=true;
            (*skipped)++;
        }
    }
    return h;
}

static colormap *ref_get_subset_palette(const colormap *map)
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

static struct ref_nearest_map *ref_nearest_init(const colormap *map, bool fast)
{
    colormap *subset_palette = ref_get_subset_palette(map);
    const unsigned int num_vantage_points = map->colors > 16 ? MIN(map->colors/(fast ? 4 : 3), subset_palette->colors) : 0;
    const unsigned long heads_size = sizeof(struct ref_head) * (num_vantage_points+1); // +1 is fallback ref_head

    const unsigned long mempool_size = (sizeof(f_pixel) + sizeof(unsigned int)) * subset_palette->colors * map->colors/5 + (1<<14);
    mempool m = NULL;
    struct ref_nearest_map *centroids = mempool_create(&m, sizeof(*centroids) + heads_size /* heads array is appended to it */, mempool_size, map->malloc, map->free);
    centroids->mempool = m;

    for(unsigned int i=0; i < map->colors; i++) {
        const float dist = ref_distance_from_nearest_other_color(map,i);
        centroids->nearest_other_color_dist[i] = dist / 4.f; // half of squared distance
    }

    centroids->map = map;

    unsigned int skipped=0;
    assert(map->colors > 0);
    bool *skip_index = alloca(sizeof(bool) * map->colors); for(unsigned int j=0; j < map->colors; j++) skip_index[j]=false;

    // floats and colordifference calculations are not perfect
    const float error_margin = fast ? 0 : 8.f/256.f/256.f;
    unsigned int h=0;
    for(; h < num_vantage_points; h++) {
        unsigned int num_candiadtes = 1+(map->colors - skipped)/((1+num_vantage_points-h)/2);

        centroids->heads[h] = ref_build_head(subset_palette->palette[h].acolor, map, num_candiadtes, &centroids->mempool, error_margin, skip_index, &skipped);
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

    centroids->heads[h] = ref_build_head((f_pixel){0,0,0,0}, map, map->colors, &centroids->mempool, error_margin, skip_index, &skipped);
    centroids->heads[h].radius = MAX_DIFF;

    // ref_get_subset_palette could have created a copy
    if (subset_palette != map->subset_palette) {
        pam_freecolormap(subset_palette);
    }

    return centroids;
}

static unsigned int ref_nearest_search(const struct ref_nearest_map *centroids, const f_pixel px, int likely_colormap_index, const float min_opaque_val, float *diff)
{
    const struct ref_head *const heads = centroids->heads;

    assert(likely_colormap_index < centroids->map->colors);
    const float guess_diff = colordifference(centroids->map->palette[likely_colormap_index].acolor, px);
    if (guess_diff < centroids->nearest_other_color_dist[likely_colormap_index]) {
        if (diff) *diff = guess_diff;
        return likely_colormap_index;
    }

    for(unsigned int i=0; /* last ref_head will always be selected */ ; i++) {
        float vantage_point_dist = colordifference(px, heads[i].vantage_point);

        if (vantage_point_dist <= heads[i].radius) {
            assert(heads[i].num_candidates);
            unsigned int ind=0;
            float dist = colordifference(px, heads[i].candidates_color[0]);

            for(unsigned int j=1; j < heads[i].num_candidates; j++) {
                float newdist = colordifference(px, heads[i].candidates_color[j]);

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

static void ref_nearest_free(struct ref_nearest_map *centroids)
{
    mempool_destroy(centroids->mempool);
}

/* xorshift */
static uint32_t rnd_state = 1;
static uint32_t rnd(const uint32_t max)
{
    rnd_state ^= rnd_state << 13;
    rnd_state ^= rnd_state >> 17;
    rnd_state ^= rnd_state << 5;
    return (rnd_state >> 4) % max;
}

static float rndf(void)
{
    return rnd(1<<24) / (float)(1<<24);
}

static float gamma_lut[256];

/* mode 0-7 is kind of the palette */
static f_pixel random_color(const unsigned int mode, const f_pixel *near)
{
    if (near && mode != 3) { // clusters
        const float size = mode & 1 ? 0.1f : 0.003f;
        f_pixel px = *near;
        px.r += (rndf() - .5f) * size;
        px.g += (rndf() - .5f) * size;
        px.b += (rndf() - .5f) * size;
        if (mode & 4) px.a = MIN(1.f, MAX(0, px.a + (rndf() - .5f) * size));
        return px;
    }
    const unsigned int step = mode == 3 ? 51 : 1; // web-safe colors have lots of ties
    const rgba_pixel px = {
        .r = rnd(256/step)*step, .g = rnd(256/step)*step, .b = rnd(256/step)*step,
        .a = mode & 4 ? rnd(256) : (mode == 1 && !rnd(20) ? 0 : 255),
    };
    return to_f(gamma_lut, px);
}

static colormap *random_palette(const unsigned int colors, const unsigned int mode)
{
    colormap *map = pam_colormap(colors, malloc, free);
    for(unsigned int i=0; i < colors; i++) {
        const f_pixel *near = i > 0 && rnd(8) < mode ? &map->palette[rnd(i)].acolor : NULL;
        map->palette[i].acolor = random_color(mode, near);
        if (i > 0 && mode == 2 && !rnd(30)) map->palette[i].acolor = map->palette[rnd(i)].acolor; // duplicates
        if (mode == 6 && !rnd(100)) map->palette[i].acolor.r += 1e-18f; // differences too small for floats
        if (mode == 6 && !rnd(100)) map->palette[i].acolor = (f_pixel){.a = rnd(2) * 1e-19f, .r = rnd(3) * 1e-20f, .g = rnd(3) * 1e-19f, .b = 0};
    }
    if (colors > 1 && rnd(2)) { // unlike the default subset, this one isn't a part of the palette
        const unsigned int subset_size = 1+rnd(colors-1);
        map->subset_palette = pam_colormap(subset_size, malloc, free);
        for(unsigned int i=0; i < subset_size; i++) {
            map->subset_palette->palette[i].acolor = random_color(mode, rnd(2) ? &map->palette[rnd(colors)].acolor : NULL);
        }
    }
    return map;
}

static f_pixel random_search(const colormap *map, const unsigned int mode, const f_pixel *last)
{
    const f_pixel a = map->palette[rnd(map->colors)].acolor, b = map->palette[rnd(map->colors)].acolor;
    float ratio = .5f;
    switch(rnd(8)) {
        case 0: return a;
        case 1: return random_color(0, NULL);
        case 2: return random_color(4, NULL);
        case 3: ratio = rndf(); // fallthrough
        case 4: // half way between two colors
            return (f_pixel){
                .a = a.a + (b.a - a.a) * ratio, .r = a.r + (b.r - a.r) * ratio,
                .g = a.g + (b.g - a.g) * ratio, .b = a.b + (b.b - a.b) * ratio,
            };
        case 5: // out of the range
            return (f_pixel){.a = rndf()*3.f-1.f, .r = rndf()*3.f-1.f, .g = rndf()*3.f-1.f, .b = rndf()*3.f-1.f};
        case 6: return random_color(5, last);
        default: return random_color(rnd(2) ? 4 : 6, &a);
    }
}

int main(int argc, char *argv[])
{
    const unsigned int palettes = argc > 1 ? atoi(argv[1]) : 200;
    if (argc > 2) rnd_state = atoi(argv[2]);
    to_f_set_gamma(gamma_lut, 0.45455);

    nearest_memo *memo = malloc(sizeof(nearest_memo) * NEAREST_MEMO_SIZE);
    unsigned long long queries = 0, uncertain = 0;

    for(unsigned int p=0; p < palettes; p++) {
        const unsigned int mode = rnd(8), colors = rnd(4) ? 1+rnd(256) : (rnd(2) ? 256 : 1+rnd(20));
        const bool fast = rnd(2);
        colormap *map = random_palette(colors, mode);
        struct nearest_map *centroids = nearest_init(map, fast);
        struct ref_nearest_map *ref = ref_nearest_init(map, fast);
        nearest_memo_init(memo, 1);

        f_pixel px = {0,0,0,0};
        unsigned int guess = 0;
        for(unsigned int i=0; i < 2000; i++, queries++) {
            if (rnd(8)) px = random_search(map, mode, &px);
            if (rnd(2)) guess = rnd(colors);

            float ref_diff, diff, memo_diff = 0;
            const unsigned int ref_match = ref_nearest_search(ref, px, guess, 1.f, &ref_diff);
            const unsigned int match = nearest_search(centroids, &px, guess, 1.f, &diff);
            const unsigned int match2 = nearest_search(centroids, &px, guess, 1.f, NULL);
            const bool use_memo = px.a >= 0; // it's for valid colors only
            const unsigned int memo_match = use_memo ? nearest_search_memo(centroids, memo, &px, guess, 1.f, &memo_diff) : match;
            if (match != ref_match || match2 != ref_match || memcmp(&diff, &ref_diff, sizeof(diff)) ||
                memo_match != ref_match || (use_memo && memcmp(&memo_diff, &ref_diff, sizeof(diff)))) {
                fprintf(stderr, "palette %u (mode %u, %u colors, fast=%d) color %g,%g,%g,%g guess %u: got %u (%g), with memo %u (%g), expected %u (%g)\n",
                    p, mode, colors, fast, px.a, px.r, px.g, px.b, guess, match, diff, memo_match, memo_diff, ref_match, ref_diff);
                return 1;
            }
            uncertain += nearest_search_certain(centroids, &px, guess, NULL) < 0;
            guess = match;
        }
        nearest_free(centroids);
        ref_nearest_free(ref);
        pam_freecolormap(map);
    }
    free(memo);
    printf("%llu searches are the same, %llu of them had to use heads\n", queries, uncertain);
    return 0;
}
