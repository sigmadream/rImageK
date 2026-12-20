#define MAX_CH 8
#define QUANTUM_RANGE 65535.0

__device__ __forceinline__ long long floor_to_i64(double v) {
    if (v != v) {
        return 0;
    }
    const double limit = 1152921504606846976.0;
    v = fmin(fmax(floor(v), -limit), limit);
    return (long long)v;
}

__device__ __forceinline__ long long edge_coord(long long c, long long n) {
    return c < 0 ? 0 : (c >= n ? n - 1 : c);
}

__device__ __forceinline__ long long rem_euclid(long long a, long long n) {
    long long r = a % n;
    return r < 0 ? r + n : r;
}

__device__ __forceinline__ long long mirror_coord(long long c, long long n) {
    if (n <= 1) {
        return 0;
    }
    long long m = rem_euclid(c, n * 2);
    return m < n ? m : (2 * n - 1) - m;
}

__device__ __forceinline__ unsigned long long dither_hash(long long x, long long y) {
    unsigned long long h = ((unsigned long long)x * 0x9E3779B97F4A7C15ULL) ^
                           ((unsigned long long)y * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

// Same ordering as VirtualPixelMethod in virtual_pixel.rs.
enum VirtualPixel {
    VP_EDGE = 0,
    VP_BACKGROUND = 1,
    VP_TRANSPARENT = 2,
    VP_BLACK = 3,
    VP_WHITE = 4,
    VP_GRAY = 5,
    VP_MIRROR = 6,
    VP_TILE = 7,
    VP_DITHER = 8,
};

__device__ const float* virtual_pixel(const float* src, long long w, long long h, int ch,
                                      long long x, long long y, int method,
                                      const float* constant) {
    if (x < 0 || y < 0 || x >= w || y >= h) {
        switch (method) {
        case VP_EDGE:
            x = edge_coord(x, w);
            y = edge_coord(y, h);
            break;
        case VP_MIRROR:
            x = mirror_coord(x, w);
            y = mirror_coord(y, h);
            break;
        case VP_TILE:
            x = rem_euclid(x, w);
            y = rem_euclid(y, h);
            break;
        case VP_DITHER: {
            unsigned long long hv = dither_hash(x, y);
            long long dx = (long long)(hv & 0x1F) - 16;
            long long dy = (long long)((hv >> 5) & 0x1F) - 16;
            x = edge_coord(edge_coord(x, w) + dx, w);
            y = edge_coord(edge_coord(y, h) + dy, h);
            break;
        }
        default:
            return constant;
        }
    }
    return src + (y * w + x) * ch;
}

// One output pixel of a separable resize pass. Mirrors convolve_1d_pixel in resize.rs.
__device__ void convolve_pixel(const float* base, long long step, int start, int count,
                               const float* weights, const float* copy_px, int ch,
                               unsigned int active_mask, int alpha_idx, int blend,
                               int clamp_out, float* out) {
    float acc[MAX_CH];
    for (int c = 0; c < ch; ++c) {
        acc[c] = 0.0f;
    }
    float alpha_weight_sum = 0.0f;
    const int use_blend = blend && alpha_idx >= 0;
    for (int k = 0; k < count; ++k) {
        const float w = weights[k];
        const float* sp = base + (long long)(start + k) * step;
        if (use_blend) {
            const float a = sp[alpha_idx] / 65535.0f;
            alpha_weight_sum += w * a;
            for (int c = 0; c < ch; ++c) {
                acc[c] += (c == alpha_idx) ? w * sp[c] : w * a * sp[c];
            }
        } else {
            for (int c = 0; c < ch; ++c) {
                acc[c] += w * sp[c];
            }
        }
    }
    for (int c = 0; c < ch; ++c) {
        if (!(active_mask & (1u << c))) {
            out[c] = copy_px[c];
            continue;
        }
        float v = acc[c];
        if (use_blend && c != alpha_idx) {
            v = alpha_weight_sum > 1.0e-12f ? acc[c] / alpha_weight_sum : 0.0f;
        }
        if (clamp_out) {
            v = fminf(fmaxf(v, 0.0f), 65535.0f);
        }
        out[c] = v;
    }
}

extern "C" __global__ void resize_horizontal(const float* src, float* dst, int src_w, int rows,
                                             int dst_w, int ch, const int* starts,
                                             const int* counts, const int* offsets,
                                             const float* weights, const int* copy_idx,
                                             unsigned int active_mask, int alpha_idx, int blend,
                                             int clamp_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= rows) {
        return;
    }
    const float* row = src + (long long)y * src_w * ch;
    convolve_pixel(row, ch, starts[x], counts[x], weights + offsets[x],
                   row + (long long)copy_idx[x] * ch, ch, active_mask, alpha_idx, blend,
                   clamp_out, dst + ((long long)y * dst_w + x) * ch);
}

extern "C" __global__ void resize_vertical(const float* src, float* dst, int cols, int src_h,
                                           int dst_h, int ch, const int* starts,
                                           const int* counts, const int* offsets,
                                           const float* weights, const int* copy_idx,
                                           unsigned int active_mask, int alpha_idx, int blend,
                                           int clamp_out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cols || y >= dst_h) {
        return;
    }
    const long long stride = (long long)cols * ch;
    const float* column = src + (long long)x * ch;
    convolve_pixel(column, stride, starts[y], counts[y], weights + offsets[y],
                   column + (long long)copy_idx[y] * stride, ch, active_mask, alpha_idx, blend,
                   clamp_out, dst + ((long long)y * cols + x) * ch);
}

// Same ordering and math as InverseMap::apply in distort.rs.
enum MapKind {
    MAP_AFFINE = 0,
    MAP_PROJECTIVE_GUARDED = 1,
    MAP_PERSPECTIVE = 2,
    MAP_BILINEAR_REVERSE = 3,
    MAP_BILINEAR_FORWARD = 4,
    MAP_SCALE = 5,
};

__device__ void apply_map(int kind, const double* p, double dx, double dy, double* sx,
                          double* sy) {
    switch (kind) {
    case MAP_AFFINE: {
        const double px = dx + p[6];
        const double py = dy + p[7];
        *sx = p[0] * px + p[2] * py + p[4];
        *sy = p[1] * px + p[3] * py + p[5];
        return;
    }
    case MAP_PROJECTIVE_GUARDED: {
        const double denom = p[6] * dx + p[7] * dy + p[8];
        if (fabs(denom) > 1.0e-12) {
            *sx = (p[0] * dx + p[1] * dy + p[2]) / denom;
            *sy = (p[3] * dx + p[4] * dy + p[5]) / denom;
        } else {
            *sx = -1.0;
            *sy = -1.0;
        }
        return;
    }
    case MAP_PERSPECTIVE: {
        const double denom = p[6] * dx + p[7] * dy + 1.0;
        *sx = (p[0] * dx + p[1] * dy + p[2]) / denom;
        *sy = (p[3] * dx + p[4] * dy + p[5]) / denom;
        return;
    }
    case MAP_BILINEAR_REVERSE:
        *sx = p[0] * dx + p[1] * dy + p[2] * dx * dy + p[3];
        *sy = p[4] * dx + p[5] * dy + p[6] * dx * dy + p[7];
        return;
    case MAP_BILINEAR_FORWARD: {
        double x = dx;
        double y = dy;
        for (int i = 0; i < 8; ++i) {
            const double rx = p[0] * x + p[1] * y + p[2] * x * y + p[3] - dx;
            const double ry = p[4] * x + p[5] * y + p[6] * x * y + p[7] - dy;
            if (fabs(rx) < 1.0e-7 && fabs(ry) < 1.0e-7) {
                break;
            }
            const double j00 = p[0] + p[2] * y;
            const double j01 = p[1] + p[2] * x;
            const double j10 = p[4] + p[6] * y;
            const double j11 = p[5] + p[6] * x;
            const double det = j00 * j11 - j01 * j10;
            if (fabs(det) < 1.0e-12) {
                break;
            }
            x -= (j11 * rx - j01 * ry) / det;
            y -= (-j10 * rx + j00 * ry) / det;
        }
        *sx = x;
        *sy = y;
        return;
    }
    default:
        *sx = dx * p[0];
        *sy = dy * p[1];
        return;
    }
}

extern "C" __global__ void inverse_map_bilinear(const float* src, float* dst, int src_w,
                                                int src_h, int dst_w, int dst_h, int ch,
                                                int kind, const double* params,
                                                int vp_method, const float* constant) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dst_w || y >= dst_h) {
        return;
    }
    double sx, sy;
    apply_map(kind, params, x + 0.5, y + 0.5, &sx, &sy);
    sx -= 0.5;
    sy -= 0.5;
    const long long x0 = floor_to_i64(sx);
    const long long y0 = floor_to_i64(sy);
    const double fx = sx - (double)x0;
    const double fy = sy - (double)y0;
    const float* p00 = virtual_pixel(src, src_w, src_h, ch, x0, y0, vp_method, constant);
    const float* p10 = virtual_pixel(src, src_w, src_h, ch, x0 + 1, y0, vp_method, constant);
    const float* p01 = virtual_pixel(src, src_w, src_h, ch, x0, y0 + 1, vp_method, constant);
    const float* p11 = virtual_pixel(src, src_w, src_h, ch, x0 + 1, y0 + 1, vp_method, constant);
    const double w00 = (1.0 - fx) * (1.0 - fy);
    const double w10 = fx * (1.0 - fy);
    const double w01 = (1.0 - fx) * fy;
    const double w11 = fx * fy;
    float* out = dst + ((long long)y * dst_w + x) * ch;
    for (int c = 0; c < ch; ++c) {
        const double v = w00 * (double)p00[c] + w10 * (double)p10[c] + w01 * (double)p01[c] +
                         w11 * (double)p11[c];
        out[c] = (float)fmin(fmax(v, 0.0), QUANTUM_RANGE);
    }
}

__device__ __forceinline__ double sample_or_bg(const float* src, long long idx, int valid,
                                               const float* bg, int c) {
    return valid ? (double)src[idx + c] : (double)bg[c];
}

extern "C" __global__ void x_shear(const float* src, float* dst, int src_w, int src_h, int ch,
                                   const float* bg, double shear, int x_offset, int dst_w) {
    const int dx = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= dst_w || y >= src_h) {
        return;
    }
    const double disp = shear * ((double)y - ((double)src_h - 1.0) * 0.5);
    const double sx = (double)dx - (double)x_offset - disp;
    const long long s0 = floor_to_i64(sx);
    const double frac = sx - (double)s0;
    const int v0 = s0 >= 0 && s0 < src_w;
    const int v1 = s0 + 1 >= 0 && s0 + 1 < src_w;
    const long long row = (long long)y * src_w;
    float* out = dst + ((long long)y * dst_w + dx) * ch;
    for (int c = 0; c < ch; ++c) {
        const double v = (1.0 - frac) * sample_or_bg(src, (row + s0) * ch, v0, bg, c) +
                         frac * sample_or_bg(src, (row + s0 + 1) * ch, v1, bg, c);
        out[c] = (float)fmin(fmax(v, 0.0), QUANTUM_RANGE);
    }
}

extern "C" __global__ void y_shear(const float* src, float* dst, int src_w, int src_h, int ch,
                                   const float* bg, double shear, int y_offset, int dst_h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= src_w || dy >= dst_h) {
        return;
    }
    const double disp = shear * ((double)x - ((double)src_w - 1.0) * 0.5);
    const double sy = (double)dy - (double)y_offset - disp;
    const long long s0 = floor_to_i64(sy);
    const double frac = sy - (double)s0;
    const int v0 = s0 >= 0 && s0 < src_h;
    const int v1 = s0 + 1 >= 0 && s0 + 1 < src_h;
    float* out = dst + ((long long)dy * src_w + x) * ch;
    for (int c = 0; c < ch; ++c) {
        const double v = (1.0 - frac) * sample_or_bg(src, (s0 * src_w + x) * ch, v0, bg, c) +
                         frac * sample_or_bg(src, ((s0 + 1) * src_w + x) * ch, v1, bg, c);
        out[c] = (float)fmin(fmax(v, 0.0), QUANTUM_RANGE);
    }
}
