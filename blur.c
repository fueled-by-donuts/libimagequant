
#include "libimagequant.h"
#include "pam.h"
#include "blur.h"

/* Averages num_rows of pixels. There can be up to 16 rows. */
static void average_rows(const unsigned char *const rows[], const unsigned int num_rows, unsigned char *restrict dst, const unsigned int width)
{
    // sum * reciprocal >> 16 is exactly sum / num_rows if num_rows * num_rows * 255 < 65536
    const unsigned short reciprocal = 65536/num_rows + 1;

    const unsigned int len = MIN(64, width);
    for(unsigned int start=0; start < width; start += len) {
        if (start > width-len) start = width-len; // the last ones overlap, because a multiple of 16 is faster
        unsigned short sum[64] = {0};
        for(unsigned int j=0; j < num_rows; j++) {
            const unsigned char *const row = rows[j] + start;
            for(unsigned int i=0; i < len; i++) sum[i] += row[i];
        }
        for(unsigned int i=0; i < len; i++) dst[start+i] = ((unsigned int)sum[i] * reciprocal) >> 16;
    }
}

/**
 * Picks maximum of neighboring pixels (blur + lighten)
 */
LIQ_PRIVATE void liq_max3(const unsigned char *restrict src, unsigned char *restrict dst, unsigned int width, unsigned int height)
{
    for(unsigned int j=0; j < height; j++) {
        const unsigned char *row = src + j*width,
        *prevrow = src + (j > 1 ? j-1 : 0)*width,
        *nextrow = src + MIN(height-1,j+1)*width;

        dst[0] = MAX(MAX(row[0],row[1]), MAX(nextrow[0],prevrow[0]));
        for(unsigned int i=1; i < width-1; i++) {
            const unsigned char t1 = MAX(row[i-1],row[i+1]);
            const unsigned char t2 = MAX(nextrow[i],prevrow[i]);
            dst[i] = MAX(row[i],MAX(t1,t2));
        }
        dst[width-1] = MAX(MAX(row[width-2],row[width-1]), MAX(nextrow[width-1],prevrow[width-1]));
        dst += width;
    }
}

/**
 * Picks minimum of neighboring pixels (blur + darken)
 */
LIQ_PRIVATE void liq_min3(const unsigned char *restrict src, unsigned char *restrict dst, unsigned int width, unsigned int height)
{
    for(unsigned int j=0; j < height; j++) {
        const unsigned char *row = src + j*width,
        *prevrow = src + (j > 1 ? j-1 : 0)*width,
        *nextrow = src + MIN(height-1,j+1)*width;

        dst[0] = MIN(MIN(row[0],row[1]), MIN(nextrow[0],prevrow[0]));
        for(unsigned int i=1; i < width-1; i++) {
            const unsigned char t1 = MIN(row[i-1],row[i+1]);
            const unsigned char t2 = MIN(nextrow[i],prevrow[i]);
            dst[i] = MIN(row[i],MIN(t1,t2));
        }
        dst[width-1] = MIN(MIN(row[width-2],row[width-1]), MIN(nextrow[width-1],prevrow[width-1]));
        dst += width;
    }
}

/*
 Filters src image and saves it to dst, overwriting tmp in the process.
 Image must be width*height pixels high. Size controls radius of box blur.
 */
LIQ_PRIVATE void liq_blur(unsigned char *src, unsigned char *tmp, unsigned char *dst, unsigned int width, unsigned int height, unsigned int size)
{
    assert(size > 0 && size <= 8);
    if (width < 2*size+1 || height < 2*size+1) {
        return;
    }

    // average of pixel i is of pixels from i-size+1 to i+size. Pixels outside of the image are the same as the nearest one in the image.
    const unsigned int num_rows = 2*size;
    const unsigned char *rows[16];
    for(unsigned int j=0; j < height; j++) {
        const unsigned char *const row = src + j*width;
        unsigned char *const tmprow = tmp + j*width;
        for(unsigned int k=0; k < num_rows; k++) {
            rows[k] = row + k + 1; // starts from i=size
        }
        average_rows(rows, num_rows, tmprow + size, width - 2*size);

        for(unsigned int i=0; i < 2*size; i++) {
            const int col = i < size ? i : width - 2*size + i;
            unsigned int sum = 0;
            for(unsigned int k=0; k < num_rows; k++) {
                sum += row[MIN((int)width-1, MAX(0, col - (int)size + 1 + (int)k))];
            }
            tmprow[col] = sum / num_rows;
        }
    }

    for(unsigned int j=0; j < height; j++) {
        for(unsigned int k=0; k < num_rows; k++) {
            rows[k] = tmp + width * MIN((int)height-1, MAX(0, (int)j - (int)size + 1 + (int)k));
        }
        average_rows(rows, num_rows, dst + j*width, width);
    }
}
