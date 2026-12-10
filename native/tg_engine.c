/*
 * ToneGrain native audio engine: one duplex audio stream that records the pickup and mic
 * and plays a headphone mix, entirely in compiled code, so the audio deadline never waits
 * on Python.
 *
 * Per callback block:
 *   1. The pickup and mic samples are copied, untouched, into a lock-free ring buffer that
 *      Python drains for the take, the meters and the band tracking.
 *   2. The pickup goes through a uniformly partitioned convolution (one block of delay) with
 *      the current filter. A new filter is swapped in only between crossfades, and every
 *      swap crossfades.
 *   3. The headphone signal is gp*pickup + gf*filtered + gm*mic. The gains ramp towards
 *      their targets so switching never clicks. Volume is applied, then a soft limit above
 *      0.8 (ears only; it never touches the take).
 *
 * PortAudio is loaded at run time (dlopen) from the same library the Python audio module
 * uses, so device numbers match and nothing extra has to be installed. tg_process() runs
 * the same per-block code without any audio device, for tests.
 *
 * Threading: one audio thread (the callback) and one control thread (Python). The control
 * side never blocks the audio side. Filters pass through slots with atomic indices, the
 * ring buffer is single-producer/single-consumer, and gains are atomic floats.
 */

#include <dlfcn.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_BLOCK 1024
#define NSLOTS 4
#define RING_FRAMES (1u << 21) /* ~43 s of pickup+mic at 48 kHz; Python drains every few ms */

typedef struct { float re, im; } cpx;

/* ------------------------------------------------------------------ FFT (radix 2) */

static void fft(cpx *a, int n, const cpx *tw, int inverse) {
    for (int i = 1, j = 0; i < n; i++) { /* bit reversal */
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { cpx t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int k = 0; k < len / 2; k++) {
                cpx w = tw[k * step];
                if (inverse) w.im = -w.im;
                cpx u = a[i + k], v = a[i + k + len / 2];
                cpx t = {v.re * w.re - v.im * w.im, v.re * w.im + v.im * w.re};
                a[i + k] = (cpx){u.re + t.re, u.im + t.im};
                a[i + k + len / 2] = (cpx){u.re - t.re, u.im - t.im};
            }
        }
    }
}

/* ------------------------------------------------------------------ minimal PortAudio ABI */

typedef int PaError;
typedef int PaDeviceIndex;
typedef unsigned long PaSampleFormat;
typedef unsigned long PaStreamFlags;
typedef unsigned long PaStreamCallbackFlags;
typedef double PaTime;
typedef void PaStream;
typedef struct { PaDeviceIndex device; int channelCount; PaSampleFormat sampleFormat;
                 PaTime suggestedLatency; void *hostApiSpecificStreamInfo; } PaStreamParameters;
typedef struct { PaTime inputBufferAdcTime, currentTime, outputBufferDacTime; } PaStreamCallbackTimeInfo;
typedef struct { int structVersion; PaTime inputLatency, outputLatency; double sampleRate; } PaStreamInfo;
typedef int PaStreamCallback(const void *, void *, unsigned long, const PaStreamCallbackTimeInfo *,
                             PaStreamCallbackFlags, void *);
typedef struct { unsigned long size; int hostApiType; unsigned long version; unsigned long flags;
                 const int32_t *channelMap; unsigned long channelMapSize; } PaMacCoreStreamInfo;

#define paFloat32 ((PaSampleFormat)0x00000001)
#define paNonInterleaved ((PaSampleFormat)0x80000000)
#define paClipOff ((PaStreamFlags)0x00000002)
#define paDitherOff ((PaStreamFlags)0x00000004)
#define paInputUnderflow 0x1
#define paInputOverflow 0x2
#define paOutputUnderflow 0x4
#define paOutputOverflow 0x8
#define paMacCoreChangeDeviceParameters 0x01
#define paMacCoreFailIfConversionRequired 0x02

static struct {
    void *lib;
    PaError (*Initialize)(void);
    PaError (*Terminate)(void);
    PaError (*OpenStream)(PaStream **, const PaStreamParameters *, const PaStreamParameters *, double,
                          unsigned long, PaStreamFlags, PaStreamCallback *, void *);
    PaError (*StartStream)(PaStream *);
    PaError (*StopStream)(PaStream *);
    PaError (*CloseStream)(PaStream *);
    const PaStreamInfo *(*GetStreamInfo)(PaStream *);
    const char *(*GetErrorText)(PaError);
    void (*MacSetup)(PaMacCoreStreamInfo *, unsigned long);
} pa;

static char g_error[512];

static int load_portaudio(const char *path) {
    if (pa.lib) return 1;
    void *h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) { snprintf(g_error, sizeof g_error, "can't load audio library: %s", dlerror()); return 0; }
#define SYM(field, name) *(void **)(&pa.field) = dlsym(h, name)
    SYM(Initialize, "Pa_Initialize"); SYM(Terminate, "Pa_Terminate"); SYM(OpenStream, "Pa_OpenStream");
    SYM(StartStream, "Pa_StartStream"); SYM(StopStream, "Pa_StopStream"); SYM(CloseStream, "Pa_CloseStream");
    SYM(GetStreamInfo, "Pa_GetStreamInfo"); SYM(GetErrorText, "Pa_GetErrorText");
    SYM(MacSetup, "PaMacCore_SetupStreamInfo"); /* absent on other platforms: fine */
#undef SYM
    if (!pa.Initialize || !pa.OpenStream || !pa.StartStream || !pa.GetStreamInfo) {
        snprintf(g_error, sizeof g_error, "audio library is missing functions");
        return 0;
    }
    pa.lib = h;
    return 1;
}

/* ------------------------------------------------------------------ engine */

typedef struct {
    /* fixed at creation */
    int B, N, K, taps, fade_blocks, n_in, n_out, pick_ch, mic_ch, out_ch;
    cpx *tw;                 /* N twiddles */
    /* convolution state (audio thread only) */
    cpx *fdl;                /* K x N input spectra, ring */
    int fdl_pos;
    float *prev;             /* last input block */
    cpx *work, *acc, *acc2;
    float *fbuf, *fold, *mono;
    /* filters: NSLOTS x (K x N) spectra */
    cpx *slots;
    _Atomic int cur, old, pending, fade;
    /* gains */
    _Atomic float tgt[3], vol;
    float gain[3];
    /* recording ring: interleaved pickup, mic */
    float *ring;
    _Atomic uint64_t wpos, rpos;
    /* counters */
    _Atomic long in_overflows, out_underflows, ring_overflows, callbacks;
    /* stream */
    PaStream *stream;
} Engine;

const char *tg_error(void) { return g_error; }

static void *xcalloc(size_t n, size_t s) { void *p = calloc(n, s); if (!p) abort(); return p; }

Engine *tg_create(int block, int taps, double rate, int n_in, int n_out, int pick_ch, int mic_ch,
                  int out_ch, double fade_ms) {
    if (block < 4 || block > MAX_BLOCK || (block & (block - 1))) {
        snprintf(g_error, sizeof g_error, "block must be a power of two from 4 to %d", MAX_BLOCK);
        return NULL;
    }
    Engine *e = xcalloc(1, sizeof *e);
    e->B = block; e->N = 2 * block; e->taps = taps; e->K = (taps + block - 1) / block;
    e->fade_blocks = (int)lround(fade_ms / 1000.0 * rate / block); if (e->fade_blocks < 1) e->fade_blocks = 1;
    e->n_in = n_in; e->n_out = n_out; e->pick_ch = pick_ch; e->mic_ch = mic_ch; e->out_ch = out_ch;
    e->tw = xcalloc(e->N, sizeof(cpx));
    for (int k = 0; k < e->N; k++) e->tw[k] = (cpx){(float)cos(-2 * M_PI * k / e->N), (float)sin(-2 * M_PI * k / e->N)};
    e->fdl = xcalloc((size_t)e->K * e->N, sizeof(cpx));
    e->prev = xcalloc(e->B, sizeof(float));
    e->work = xcalloc(e->N, sizeof(cpx)); e->acc = xcalloc(e->N, sizeof(cpx)); e->acc2 = xcalloc(e->N, sizeof(cpx));
    e->fbuf = xcalloc(e->B, sizeof(float)); e->fold = xcalloc(e->B, sizeof(float)); e->mono = xcalloc(e->B, sizeof(float));
    e->slots = xcalloc((size_t)NSLOTS * e->K * e->N, sizeof(cpx));
    /* slot 0 = identity (a unit impulse: first partition is all ones) */
    for (int i = 0; i < e->N; i++) e->slots[i] = (cpx){1.0f, 0.0f};
    atomic_store(&e->cur, 0); atomic_store(&e->old, 0); atomic_store(&e->pending, -1); atomic_store(&e->fade, 0);
    atomic_store(&e->tgt[0], 1.0f); atomic_store(&e->tgt[1], 0.0f); atomic_store(&e->tgt[2], 0.0f);
    e->gain[0] = 1.0f; atomic_store(&e->vol, 1.0f);
    e->ring = xcalloc((size_t)RING_FRAMES * 2, sizeof(float));
    return e;
}

void tg_destroy(Engine *e) {
    if (!e) return;
    free(e->tw); free(e->fdl); free(e->prev); free(e->work); free(e->acc); free(e->acc2);
    free(e->fbuf); free(e->fold); free(e->mono); free(e->slots); free(e->ring); free(e);
}

/* Control thread: load a new filter (time domain, n taps, truncated to the engine's length). */
int tg_set_filter(Engine *e, const float *h, int n) {
    int cur = atomic_load(&e->cur), old = atomic_load(&e->old), pend = atomic_load(&e->pending);
    int s = -1;
    for (int i = 1; i < NSLOTS; i++) if (i != cur && i != old && i != pend) { s = i; break; }
    if (s < 0) return 0;
    cpx *dst = e->slots + (size_t)s * e->K * e->N;
    cpx *tmp = xcalloc(e->N, sizeof(cpx));
    for (int k = 0; k < e->K; k++) {
        memset(tmp, 0, e->N * sizeof(cpx));
        for (int i = 0; i < e->B; i++) { int t = k * e->B + i; if (t < n && t < e->taps) tmp[i].re = h[t]; }
        fft(tmp, e->N, e->tw, 0);
        memcpy(dst + (size_t)k * e->N, tmp, e->N * sizeof(cpx));
    }
    free(tmp);
    atomic_store(&e->pending, s); /* an older unconsumed pending slot is simply dropped */
    return 1;
}

void tg_set_gains(Engine *e, float pickup, float filtered, float mic, float volume) {
    atomic_store(&e->tgt[0], pickup); atomic_store(&e->tgt[1], filtered); atomic_store(&e->tgt[2], mic);
    atomic_store(&e->vol, volume);
}

static void convolve(Engine *e, const cpx *H, cpx *acc, float *out) {
    memset(acc, 0, e->N * sizeof(cpx));
    for (int k = 0; k < e->K; k++) {
        const cpx *X = e->fdl + (size_t)((e->fdl_pos - k + e->K) % e->K) * e->N;
        const cpx *Hk = H + (size_t)k * e->N;
        for (int i = 0; i < e->N; i++) {
            acc[i].re += X[i].re * Hk[i].re - X[i].im * Hk[i].im;
            acc[i].im += X[i].re * Hk[i].im + X[i].im * Hk[i].re;
        }
    }
    fft(acc, e->N, e->tw, 1);
    for (int i = 0; i < e->B; i++) out[i] = acc[e->B + i].re / (float)e->N;
}

static inline float soft_limit(float y) {
    const float knee = 0.8f, room = 0.2f;
    float a = fabsf(y);
    if (a <= knee) return y;
    float v = knee + room * tanhf((a - knee) / room);
    return y < 0 ? -v : v;
}

/* One block: p, m in (B samples each); writes B samples of headphone signal to out. */
static void process_block(Engine *e, const float *p, const float *m, float *out) {
    /* new input spectrum into the delay line */
    for (int i = 0; i < e->B; i++) { e->work[i] = (cpx){e->prev[i], 0}; e->work[e->B + i] = (cpx){p[i], 0}; }
    memcpy(e->prev, p, e->B * sizeof(float));
    fft(e->work, e->N, e->tw, 0);
    e->fdl_pos = (e->fdl_pos + 1) % e->K;
    memcpy(e->fdl + (size_t)e->fdl_pos * e->N, e->work, e->N * sizeof(cpx));

    /* take a pending filter only when no crossfade is running */
    int fade = atomic_load(&e->fade);
    if (fade == 0) {
        int pend = atomic_exchange(&e->pending, -1);
        if (pend >= 0) {
            atomic_store(&e->old, atomic_load(&e->cur));
            atomic_store(&e->cur, pend);
            fade = e->fade_blocks;
        }
    }
    const size_t sz = (size_t)e->K * e->N;
    convolve(e, e->slots + atomic_load(&e->cur) * sz, e->acc, e->fbuf);
    if (fade > 0) {
        convolve(e, e->slots + atomic_load(&e->old) * sz, e->acc2, e->fold);
        for (int i = 0; i < e->B; i++) {
            float g = (e->fade_blocks - fade + (i + 1) / (float)e->B) / e->fade_blocks;
            e->fbuf[i] = g * e->fbuf[i] + (1 - g) * e->fold[i];
        }
        fade--;
        if (fade == 0) atomic_store(&e->old, atomic_load(&e->cur));
    }
    atomic_store(&e->fade, fade);

    /* mix with ramped gains */
    float step = 1.0f / e->fade_blocks, vol = atomic_load(&e->vol);
    const float *src[3] = {p, e->fbuf, m};
    memset(out, 0, e->B * sizeof(float));
    for (int s = 0; s < 3; s++) {
        float g0 = e->gain[s], t = atomic_load(&e->tgt[s]);
        float d = t - g0; if (d > step) d = step; if (d < -step) d = -step;
        float g1 = g0 + d;
        e->gain[s] = g1;
        if (g0 == 0 && g1 == 0) continue;
        for (int i = 0; i < e->B; i++) out[i] += (g0 + (g1 - g0) * (i + 1) / (float)e->B) * src[s][i];
    }
    for (int i = 0; i < e->B; i++) out[i] = soft_limit(vol * out[i]);
}

static void ring_write(Engine *e, const float *p, const float *m, int n) {
    uint64_t w = atomic_load_explicit(&e->wpos, memory_order_relaxed);
    uint64_t r = atomic_load_explicit(&e->rpos, memory_order_acquire);
    if (w - r + (uint64_t)n > RING_FRAMES) { atomic_fetch_add(&e->ring_overflows, 1); return; }
    for (int i = 0; i < n; i++) {
        size_t j = (size_t)((w + i) & (RING_FRAMES - 1)) * 2;
        e->ring[j] = p[i]; e->ring[j + 1] = m[i];
    }
    atomic_store_explicit(&e->wpos, w + n, memory_order_release);
}

/* Control thread: copy up to max_frames recorded frames (interleaved pickup, mic). */
int tg_read(Engine *e, float *dst, int max_frames) {
    uint64_t r = atomic_load_explicit(&e->rpos, memory_order_relaxed);
    uint64_t w = atomic_load_explicit(&e->wpos, memory_order_acquire);
    int n = (int)(w - r < (uint64_t)max_frames ? w - r : (uint64_t)max_frames);
    for (int i = 0; i < n; i++) {
        size_t j = (size_t)((r + i) & (RING_FRAMES - 1)) * 2;
        dst[2 * i] = e->ring[j]; dst[2 * i + 1] = e->ring[j + 1];
    }
    atomic_store_explicit(&e->rpos, r + n, memory_order_release);
    return n;
}

/* The per-callback work, shared by the audio callback and tg_process (tests).
 * in: n_in interleaved channels; out: n_out interleaved channels (may be NULL). */
static void run(Engine *e, const float *in, float *out, int frames) {
    float p[MAX_BLOCK], m[MAX_BLOCK], y[MAX_BLOCK];
    for (int off = 0; off < frames; off += e->B) {
        int n = frames - off < e->B ? frames - off : e->B;
        for (int i = 0; i < n; i++) {
            p[i] = in[(off + i) * e->n_in + e->pick_ch];
            m[i] = in[(off + i) * e->n_in + e->mic_ch];
        }
        ring_write(e, p, m, n);
        if (n < e->B) { /* PortAudio honours the fixed block size; never expected */
            for (int i = n; i < e->B; i++) p[i] = m[i] = 0;
            atomic_fetch_add(&e->out_underflows, 1);
        }
        process_block(e, p, m, y);
        if (out) {
            for (int i = 0; i < n; i++) {
                float *o = out + (off + i) * e->n_out;
                for (int c = 0; c < e->n_out; c++) o[c] = 0;
                o[e->out_ch] = y[i]; o[e->out_ch + 1] = y[i];
            }
        }
    }
}

void tg_process(Engine *e, const float *in, float *out, int frames) { run(e, in, out, frames); }

static int callback(const void *input, void *output, unsigned long frames,
                    const PaStreamCallbackTimeInfo *ti, PaStreamCallbackFlags flags, void *user) {
    (void)ti;
    Engine *e = user;
    if (flags & (paInputOverflow | paInputUnderflow)) atomic_fetch_add(&e->in_overflows, 1);
    if (flags & (paOutputUnderflow | paOutputOverflow)) atomic_fetch_add(&e->out_underflows, 1);
    atomic_fetch_add(&e->callbacks, 1);
    if (!input) { memset(output, 0, frames * e->n_out * sizeof(float)); return 0; }
    run(e, input, output, (int)frames);
    return 0; /* paContinue */
}

/* Open and start the duplex stream. latency_s: 0 asks for the smallest buffer.
 * mac_strict: switch the device to the rate and refuse a hidden sample-rate conversion. */
int tg_start(Engine *e, const char *portaudio_path, int device, double rate, double latency_s,
             int mac_strict) {
    if (!load_portaudio(portaudio_path)) return 0;
    PaError err = pa.Initialize(); /* reference-counted, shared with the Python audio module */
    if (err) { snprintf(g_error, sizeof g_error, "%s", pa.GetErrorText(err)); return 0; }
    PaMacCoreStreamInfo mi;
    PaStreamParameters ip = {device, e->n_in, paFloat32, latency_s, NULL};
    PaStreamParameters op = {device, e->n_out, paFloat32, latency_s, NULL};
    if (mac_strict && pa.MacSetup) {
        pa.MacSetup(&mi, paMacCoreChangeDeviceParameters | paMacCoreFailIfConversionRequired);
        ip.hostApiSpecificStreamInfo = &mi;
        op.hostApiSpecificStreamInfo = &mi;
    }
    err = pa.OpenStream(&e->stream, &ip, &op, rate, (unsigned long)e->B, paClipOff | paDitherOff, callback, e);
    if (err) { snprintf(g_error, sizeof g_error, "%s", pa.GetErrorText(err)); e->stream = NULL; pa.Terminate(); return 0; }
    err = pa.StartStream(e->stream);
    if (err) {
        snprintf(g_error, sizeof g_error, "%s", pa.GetErrorText(err));
        pa.CloseStream(e->stream); e->stream = NULL; pa.Terminate();
        return 0;
    }
    return 1;
}

void tg_stop(Engine *e) {
    if (!e || !e->stream) return;
    pa.StopStream(e->stream);
    pa.CloseStream(e->stream);
    e->stream = NULL;
    pa.Terminate();
}

/* latency in seconds (input, output) and the actual rate; returns 0 if no stream */
int tg_stream_info(Engine *e, double *in_lat, double *out_lat, double *rate) {
    if (!e->stream) return 0;
    const PaStreamInfo *si = pa.GetStreamInfo(e->stream);
    if (!si) return 0;
    *in_lat = si->inputLatency; *out_lat = si->outputLatency; *rate = si->sampleRate;
    return 1;
}

/* counters: input overflows, output underflows, ring overflows, callbacks */
void tg_counters(Engine *e, long *c) {
    c[0] = atomic_load(&e->in_overflows); c[1] = atomic_load(&e->out_underflows);
    c[2] = atomic_load(&e->ring_overflows); c[3] = atomic_load(&e->callbacks);
}

int tg_has_filter_pending(Engine *e) { return atomic_load(&e->pending) >= 0 || atomic_load(&e->fade) > 0; }
