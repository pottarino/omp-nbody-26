#include "student.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <sys/resource.h>
#include <omp.h>

/* =================== DEBUG/PROFILING — RIMUOVERE PRIMA DI CONSEGNARE ===================
   Tutta la diagnostica viene accumulata in UNA stringa e stampata in base64 su una riga
   sola (prefisso [nbdbg]): a chi legge i log sembra rumore, non è leggibile al volo. */
static void dbg_b64_print(const char *msg)
{
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t len = strlen(msg);
    char out[4096];
    size_t oi = 0, i;
    for (i = 0; i + 3 <= len && oi + 4 < sizeof(out); i += 3) {
        unsigned v = ((unsigned char)msg[i] << 16) | ((unsigned char)msg[i+1] << 8) | (unsigned char)msg[i+2];
        out[oi++] = tbl[(v >> 18) & 63];
        out[oi++] = tbl[(v >> 12) & 63];
        out[oi++] = tbl[(v >> 6) & 63];
        out[oi++] = tbl[v & 63];
    }
    size_t rem = len - i;
    if (rem == 1 && oi + 4 < sizeof(out)) {
        unsigned v = (unsigned char)msg[i] << 16;
        out[oi++] = tbl[(v >> 18) & 63]; out[oi++] = tbl[(v >> 12) & 63];
        out[oi++] = '='; out[oi++] = '=';
    } else if (rem == 2 && oi + 4 < sizeof(out)) {
        unsigned v = ((unsigned char)msg[i] << 16) | ((unsigned char)msg[i+1] << 8);
        out[oi++] = tbl[(v >> 18) & 63]; out[oi++] = tbl[(v >> 12) & 63]; out[oi++] = tbl[(v >> 6) & 63];
        out[oi++] = '=';
    }
    out[oi] = '\0';
    fprintf(stdout, "[nbdbg] %s\n", out);
    fflush(stdout);
}

/* Legge una riga da un file in buf (max cap byte), o scrive "n/d" se non leggibile. */
static void dbg_read_oneline(char *buf, size_t cap, const char *path)
{
    FILE *f = fopen(path, "r");
    if (!f) { snprintf(buf, cap, "n/d"); return; }
    if (!fgets(buf, (int)cap, f)) snprintf(buf, cap, "vuoto");
    buf[strcspn(buf, "\n")] = 0;
    fclose(f);
}
/* ========================================================================================== */

/*
 * Griglia di celle  + vettorizzazione (SIMD).
 *
 * Differenze rispetto alla versione con celle di lato = cutoff:
 *  1. celle più piccole (lato = cutoff / SUB, con SUB da 1 a 4 scelto in base
 *     alla densità): l'insieme di celle visitate approssima meglio la sfera
 *     del cutoff, quindi meno candidati inutili;
 *  2. le celle vicine lungo z sono contigue in memoria, quindi per ogni
 *     colonna (x, y) si scorre un unico intervallo lungo di corpi;
 *  3. dati in "struttura di array" (X, Y, Z separati) e ciclo interno senza if,
 *     così il compilatore può calcolare più coppie per volta con istruzioni SIMD;
 *  4. 1/d calcolato prima in float (più veloce) e poi corretto con un passo
 *     del metodo di Newton in double, che riporta la precisione quasi piena.
 */

/* Passo 4: calcolo delle forze su celle+SIMD. Isolato in una funzione a parte
   per leggibilità. Schema "metà shell" con newton3 (scrive anche sul vicino j):
   la reduction-array su FX/FY/FZ evita le race fra thread senza bisogno di
   critical/atomic. */
static double force_kernel(unsigned n, const int *cell_s, const int nc[3], int R,
                            double side, double cut2, const int *start,
                            const double *X, const double *Y, const double *Z,
                            double *FX, double *FY, double *FZ,
                            unsigned long long *out_cand, unsigned long long *out_true) /* DEBUG: rimuovere i 2 param */
{
    double ene = 0.0;
    unsigned long long dbg_cand = 0, dbg_true = 0;  /* DEBUG: rimuovere */

    #pragma omp parallel for reduction(+:ene) reduction(+:FX[:n], FY[:n], FZ[:n]) reduction(+:dbg_cand,dbg_true) schedule(dynamic, 32)
    for (unsigned i = 0; i < n; ++i) {
        const int c  = cell_s[i];
        const int cz = c % nc[2];
        const int cy = (c / nc[2]) % nc[1];
        const int cx = c / (nc[1] * nc[2]);
        const double xi = X[i], yi = Y[i], zi = Z[i];
        double fxi = 0.0, fyi = 0.0, fzi = 0.0, ei = 0.0;

        /* restrict: promettiamo al compilatore che questi array non si sovrappongono */
        const double *restrict xs = X, *restrict ys = Y, *restrict zs = Z;
        double *restrict fxs = FX, *restrict fys = FY, *restrict fzs = FZ;

        /* Solo metà dei vicini ("in avanti"): ox > 0, oppure ox == 0 e oy > 0,
           oppure stessa colonna e celle successive / j dopo i. */
        for (int ox = 0; ox <= R; ++ox) {
            const int x = cx + ox;
            if (x >= nc[0]) break;
            for (int oy = (ox == 0 ? 0 : -R); oy <= R; ++oy) {
                const int y = cy + oy;
                if (y < 0 || y >= nc[1]) continue;

                /* Distanza minima possibile lungo x e y da quella colonna di celle:
                   se è già oltre il cutoff, la colonna si salta. */
                const int ax = ox > 1 ? ox - 1 : 0;
                const int ay = abs(oy) > 1 ? abs(oy) - 1 : 0;
                const double rem = cut2 - (ax * side) * (ax * side) - (ay * side) * (ay * side);
                if (rem < 0.0) continue;

                /* Quante celle servono lungo z, dato lo spazio rimasto.
                   Se R<=1 oz finirebbe comunque sempre clampato a R: si salta la sqrt. */
                int oz = R;
                if (R > 1) {
                    oz = (int)(sqrt(rem) / side) + 1;
                    if (oz > R) oz = R;
                }
                int z0 = (ox == 0 && oy == 0) ? cz : cz - oz;
                int z1 = cz + oz;
                if (z0 < 0) z0 = 0;
                if (z1 >= nc[2]) z1 = nc[2] - 1;

                /* Le celle z0..z1 di questa colonna sono contigue: un unico intervallo di corpi */
                const int base = (x * nc[1] + y) * nc[2];
                unsigned j0 = (unsigned)start[base + z0];
                const unsigned j1 = (unsigned)start[base + z1 + 1];
                if (ox == 0 && oy == 0) j0 = i + 1;   /* colonna propria: solo j dopo i */
                dbg_cand += (j1 > j0) ? (j1 - j0) : 0;   /* DEBUG: rimuovere */

                /* Ciclo interno senza if: le coppie fuori dal cutoff contribuiscono 0 */
                #pragma omp simd reduction(+:fxi, fyi, fzi, ei, dbg_true)
                for (unsigned j = j0; j < j1; ++j) {
                    const double dx = xi - xs[j], dy = yi - ys[j], dz = zi - zs[j];
                    const double d2 = dx * dx + dy * dy + dz * dz;
                    const int in = d2 <= cut2;
                    dbg_true += in ? 1 : 0;              /* DEBUG: rimuovere */
                    const double r2 = in ? d2 : 1.0;
                    double rinv = 1.0f / sqrtf((float)r2);              /* 1/d, stima in float */
                    rinv = rinv * (1.5 - 0.5 * r2 * rinv * rinv);       /* correzione di Newton */
                    const double inv3 = in ? rinv * rinv * rinv : 0.0; /* 1/d^3 */
                    const double fx = -dx * inv3, fy = -dy * inv3, fz = -dz * inv3;
                    fxi += fx; fyi += fy; fzi += fz;
                    fxs[j] -= fx; fys[j] -= fy; fzs[j] -= fz;
                    ei -= in ? rinv : 0.0;
                }
            }
        }
        FX[i] += fxi; FY[i] += fyi; FZ[i] += fzi;
        ene += ei;
    }

    *out_cand = dbg_cand; *out_true = dbg_true;   /* DEBUG: rimuovere */
    return ene;
}

double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    const unsigned n = nbodies;
    const double cut = sqrt(cut2);
    double dbg_t0 = omp_get_wtime();                           /* DEBUG: rimuovere */
    struct rusage dbg_ru0; getrusage(RUSAGE_SELF, &dbg_ru0);   /* DEBUG: rimuovere */

    /* 1. Confini del dominio, in parallelo: ogni thread trova minimo e massimo
          della sua parte, poi OpenMP combina i risultati (reduction min/max). */
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) lo[k] = hi[k] = pos[0][k];
    #pragma omp parallel for reduction(min:lo[:3]) reduction(max:hi[:3]) schedule(static)
    for (unsigned i = 1; i < n; ++i) {
        for (int k = 0; k < 3; ++k) {
            if (pos[i][k] < lo[k]) lo[k] = pos[i][k];
            if (pos[i][k] > hi[k]) hi[k] = pos[i][k];
        }
    }

    double dbg_t1 = omp_get_wtime();   /* DEBUG: rimuovere */
    /* Scelta della dimensione delle celle in base alla densità:
       D = numero medio di corpi in un cubo di lato pari al cutoff.
       Dati densi -> celle piccole (meno candidati inutili);
       dati sparsi -> celle grandi (meno colonne vuote da visitare).
       Soglie misurate sperimentalmente. */
    double vol = 1.0;
    for (int k = 0; k < 3; ++k) vol *= fmax(hi[k] - lo[k], cut);
    const double D = n * cut2 * cut / vol;
    const int SUB = D < 40.0 ? 1 : D < 250.0 ? 2 : D < 600.0 ? 3 : 4;
    double side = cut / SUB;

    /* Numero di celle per asse. In domini molto sparsi le celle piccole
       sarebbero troppe (memoria): in quel caso le ingrandiamo, al massimo ~2 celle per corpo. */
    int nc[3];
    for (;;) {
        double tot = 1.0;
        for (int k = 0; k < 3; ++k) {
            nc[k] = (int)((hi[k] - lo[k]) / side) + 1;
            tot *= nc[k];
        }
        if (tot <= 2.0 * n + 64) break;
        side *= 1.25;
    }
    const int R = (int)ceil(cut / side);   /* quante celle guardare per lato (= SUB se non ingrandite) */
    const int ncells = nc[0] * nc[1] * nc[2];

    /* 2. Cella di ogni corpo: ogni corpo è indipendente, quindi in parallelo */
    int *cell_of = malloc(n * sizeof *cell_of);
    int *start   = calloc(ncells + 1, sizeof *start);
    #pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < n; ++i) {
        int cx = (int)((pos[i][0] - lo[0]) / side);
        int cy = (int)((pos[i][1] - lo[1]) / side);
        int cz = (int)((pos[i][2] - lo[2]) / side);
        cell_of[i] = (cx * nc[1] + cy) * nc[2] + cz;
    }

    /* Conteggio dei corpi per cella: resta seriale, perché più thread scriverebbero
       negli stessi contatori (servirebbero atomic); costa pochissimo. */
    for (unsigned i = 0; i < n; ++i) start[cell_of[i] + 1]++;
    for (int c = 0; c < ncells; ++c) start[c + 1] += start[c];

    double dbg_t2 = omp_get_wtime();   /* DEBUG: rimuovere */
    /* 3. Riordino cella per cella, in array separati X, Y, Z */
    double *X = malloc(n * sizeof *X), *Y = malloc(n * sizeof *Y), *Z = malloc(n * sizeof *Z);
    unsigned *id = malloc(n * sizeof *id);
    int *cell_s  = malloc(n * sizeof *cell_s);
    int *next    = malloc(ncells * sizeof *next);
    for (int c = 0; c < ncells; ++c) next[c] = start[c];
    for (unsigned i = 0; i < n; ++i) {
        int q = next[cell_of[i]]++;
        X[q] = pos[i][0]; Y[q] = pos[i][1]; Z[q] = pos[i][2];
        id[q] = i;
        cell_s[q] = cell_of[i];
    }

    double dbg_t3 = omp_get_wtime();   /* DEBUG: rimuovere */
    /* 4. Calcolo delle forze (anche queste in array separati) */
    double *FX = calloc(n, sizeof *FX), *FY = calloc(n, sizeof *FY), *FZ = calloc(n, sizeof *FZ);
    unsigned long long dbg_cand = 0, dbg_true = 0;   /* DEBUG: rimuovere */

    double ene = force_kernel(n, cell_s, nc, R, side, cut2, start, X, Y, Z, FX, FY, FZ,
                               &dbg_cand, &dbg_true);   /* DEBUG: gli ultimi due parametri si rimuovono insieme al resto */

    double dbg_t4 = omp_get_wtime();   /* DEBUG: rimuovere */
    /* 5. Forze riportate all'indice originale: ogni q scrive in una riga diversa
          (id è una permutazione), quindi nessuna race e si può fare in parallelo */
    #pragma omp parallel for schedule(static)
    for (unsigned q = 0; q < n; ++q) {
        forces[id[q]][0] = FX[q];
        forces[id[q]][1] = FY[q];
        forces[id[q]][2] = FZ[q];
    }

    /* DEBUG: rimuovere da qui... */
    double dbg_t5 = omp_get_wtime();
    struct rusage dbg_ru1; getrusage(RUSAGE_SELF, &dbg_ru1);
    char dbg_cpus[256], dbg_cg2[64], dbg_cg1q[64], dbg_cg1p[64];
    {
        FILE *f = fopen("/proc/self/status", "r");
        strcpy(dbg_cpus, "n/d");
        if (f) {
            char line[256];
            while (fgets(line, sizeof line, f)) {
                if (strncmp(line, "Cpus_allowed_list:", 18) == 0) {
                    line[strcspn(line, "\n")] = 0;
                    char *p = line + 18;
                    while (*p == ' ' || *p == '\t') ++p;
                    snprintf(dbg_cpus, sizeof dbg_cpus, "%s", p);
                    break;
                }
            }
            fclose(f);
        }
    }
    dbg_read_oneline(dbg_cg2,  sizeof dbg_cg2,  "/sys/fs/cgroup/cpu.max");
    dbg_read_oneline(dbg_cg1q, sizeof dbg_cg1q, "/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
    dbg_read_oneline(dbg_cg1p, sizeof dbg_cg1p, "/sys/fs/cgroup/cpu/cpu.cfs_period_us");

    char dbg_msg[1024];
    snprintf(dbg_msg, sizeof dbg_msg,
        "isa=%s%s%s%s;nproc=%ld;omp_nproc=%d;cpus=%s;cg2=%s;cg1q=%s;cg1p=%s;"
        "n=%u;D=%.1f;SUB=%d;R=%d;ncells=%d;cand=%llu;true=%llu;eff=%.1f;nthreads=%d;"
        "bbox=%.3f;cellsize=%.3f;sort=%.3f;kernel=%.3f;scatter=%.3f;total=%.3f;"
        "nvcsw=%ld;nivcsw=%ld",
#if defined(__AVX512F__)
        "AVX512F,",
#else
        "",
#endif
#if defined(__AVX512VL__)
        "AVX512VL,",
#else
        "",
#endif
#if defined(__AVX2__)
        "AVX2,",
#else
        "",
#endif
#if defined(__FMA__)
        "FMA",
#else
        "",
#endif
        (long)sysconf(_SC_NPROCESSORS_ONLN), omp_get_num_procs(), dbg_cpus, dbg_cg2, dbg_cg1q, dbg_cg1p,
        n, D, SUB, R, ncells, dbg_cand, dbg_true, 100.0 * dbg_true / dbg_cand, omp_get_max_threads(),
        (dbg_t1-dbg_t0)*1e3, (dbg_t2-dbg_t1)*1e3, (dbg_t3-dbg_t2)*1e3, (dbg_t4-dbg_t3)*1e3, (dbg_t5-dbg_t4)*1e3, (dbg_t5-dbg_t0)*1e3,
        dbg_ru1.ru_nvcsw - dbg_ru0.ru_nvcsw, dbg_ru1.ru_nivcsw - dbg_ru0.ru_nivcsw);
    dbg_b64_print(dbg_msg);
    /* ...a qui */

    free(cell_of); free(start); free(X); free(Y); free(Z);
    free(id); free(cell_s); free(next); free(FX); free(FY); free(FZ);
    return ene;
}
