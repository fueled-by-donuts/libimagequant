//
//  nearest.h
//  pngquant
//
struct nearest_map;
LIQ_PRIVATE struct nearest_map *nearest_init(const colormap *palette, const bool fast);
LIQ_PRIVATE unsigned int nearest_search(const struct nearest_map *map, const f_pixel *px, const int palette_index_guess, const float min_opaque, float *diff);

#define NEAREST_MEMO_SIZE 1024 // power of 2
typedef struct {
    f_pixel color;
    float diff;
    unsigned int match;
} nearest_memo;
LIQ_PRIVATE void nearest_memo_init(nearest_memo memo[], const unsigned int num_memos);
LIQ_PRIVATE unsigned int nearest_search_memo(const struct nearest_map *map, nearest_memo memo[], const f_pixel *px, const int palette_index_guess, const float min_opaque, float *diff);
LIQ_PRIVATE void nearest_free(struct nearest_map *map);
