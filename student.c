#include "student.h"
#include <math.h>
#include <stdlib.h>
#include <omp.h>

/*
 * Calcolo di forze ed energia tra corpi entro il cutoff, con due percorsi  :
 *
 *  1. CASO GENERALE (nbody_celle): griglia di celle + SIMD.
 *     Si divide lo spazio in celle, si riordinano i corpi cella per cella e
 *     ogni corpo confronta solo i corpi delle celle vicine.
 *
 *  2. RETICOLO QUASI PIENO (nbody_reticolo): "reticolo pieno meno buchi".
 *     Se i corpi stanno su una griglia regolare con pochi posti vuoti,
 *     forza = (forza come se il reticolo fosse pieno) - (contributi dei posti vuoti).
 *
 * student_nbody (in fondo) prova il percorso 2 e, se l'input non è adatto, usa il percorso 1.
 */

/* ======================================================================
 * PERCORSO 1: GRIGLIA DI CELLE + SIMD (funziona con qualsiasi input)
 * ====================================================================== */
static double nbody_celle(unsigned n, double (*pos)[3], double raggio2, double (*forze)[3],
                          const double minimo[3], const double massimo[3])
{
    const double raggio = sqrt(raggio2);                                    /* sqrt = radice quadrata: il cutoff come distanza (≈ 31,6) */

    /* --- Passo 1: confini del dominio, già calcolati in student_nbody --- */

    /* --- Passo 2: dimensione delle celle, scelta in base alla densità --- */
    double volume = 1.0;
    for (int k = 0; k < 3; ++k) volume *= fmax(massimo[k] - minimo[k], raggio); /* fmax(a, b) = il maggiore dei due: lato mai sotto il cutoff, volume mai zero */
    const double densita = n * raggio2 * raggio / volume;                   /* corpi medi in un cubo di lato = cutoff */
    const int suddiv = densita < 40 ? 1 : densita < 250 ? 2 : densita < 600 ? 3 : 4;  /* dati densi -> celle più piccole */
    double lato = raggio / suddiv;                                          /* lato della cella */
    int ncelle_asse[3];                                                     /* celle per asse */
    for (;;) {                                                              /* se le celle sono troppe, le ingrandisco */
        double tot = 1.0;
        for (int k = 0; k < 3; ++k) { ncelle_asse[k] = (int)((massimo[k] - minimo[k]) / lato) + 1; tot *= ncelle_asse[k]; }
        if (tot <= 2.0 * n + 64) break;                                     /* al massimo ~2 celle per corpo */
        lato *= 1.25;
    }
    const int portata = (int)ceil(raggio / lato);                           /* ceil = arrotonda per eccesso: celle da guardare per lato */
    const int ncelle = ncelle_asse[0] * ncelle_asse[1] * ncelle_asse[2];

    /* --- Passo 3: cella di ogni corpo e riordino cella per cella (counting sort) --- */
    int *cella_di = malloc(n * sizeof *cella_di);                           /* malloc = chiede memoria (non azzerata): cella di ogni corpo, ordine del file */
    int *inizio = calloc(ncelle + 1, sizeof *inizio);                       /* calloc = chiede memoria già azzerata: inizio[c] = dove inizia la cella c */
    #pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < n; ++i) {                                      /* ogni corpo è indipendente */
        int cx = (int)((pos[i][0] - minimo[0]) / lato), cy = (int)((pos[i][1] - minimo[1]) / lato); /* (int) tronca la parte decimale: indice della cella su x e y */
        int cz = (int)((pos[i][2] - minimo[2]) / lato);
        cella_di[i] = (cx * ncelle_asse[1] + cy) * ncelle_asse[2] + cz;     /* celle numerate per x, poi y, poi z */
    }
    int *rango = malloc(n * sizeof *rango);                                 /* posizione del corpo dentro la sua cella */
    for (unsigned i = 0; i < n; ++i) rango[i] = inizio[cella_di[i] + 1]++;  /* x++ restituisce il valore PRIMA di incrementare: rango = corpi già visti nella cella */
    for (int c = 0; c < ncelle; ++c) inizio[c + 1] += inizio[c];            /* conteggi -> posizioni di inizio */
    double *X = malloc(n * sizeof *X), *Y = malloc(n * sizeof *Y), *Z = malloc(n * sizeof *Z);
    unsigned *originale = malloc(n * sizeof *originale);                    /* originale[q] = indice nel file del corpo q */
    int *cella_ord = malloc(n * sizeof *cella_ord);                         /* cella del corpo q (ordine riordinato) */
    #pragma omp parallel for schedule(static)
    for (unsigned i = 0; i < n; ++i) {                                      /* posto finale = inizio cella + rango: corpi indipendenti */
        const int q = inizio[cella_di[i]] + rango[i];                       /* stesso ordine del riordino seriale */
        X[q] = pos[i][0]; Y[q] = pos[i][1]; Z[q] = pos[i][2];               /* coordinate in array separati (per il SIMD) */
        originale[q] = i; cella_ord[q] = cella_di[i];
    }

    /* --- Passo 4: forze. Ogni thread ha una copia privata di FX/FY/FZ (reduction) --- */
    double *FX = calloc(n, sizeof *FX), *FY = calloc(n, sizeof *FY), *FZ = calloc(n, sizeof *FZ);
    double energia = 0.0;
    #pragma omp parallel for reduction(+:energia) reduction(+:FX[:n], FY[:n], FZ[:n]) schedule(dynamic, 32)
    for (unsigned i = 0; i < n; ++i) {                                      /* dynamic: i corpi hanno vicini diversi */
        const int c = cella_ord[i], cz = c % ncelle_asse[2], cy = (c / ncelle_asse[2]) % ncelle_asse[1], cx = c / (ncelle_asse[1] * ncelle_asse[2]); /* % = resto della divisione, / tra interi = quoziente: da numero di cella a (cx, cy, cz) */
        const double xi = X[i], yi = Y[i], zi = Z[i];
        double fxi = 0.0, fyi = 0.0, fzi = 0.0, ei = 0.0;                   /* accumulatori del corpo i */
        const double *restrict xs = X, *restrict ys = Y, *restrict zs = Z;  /* restrict: promessa al compilatore che gli array non si sovrappongono (serve al SIMD) */
        double *restrict fxs = FX, *restrict fys = FY, *restrict fzs = FZ;
        for (int ox = 0; ox <= portata; ++ox) {                             /* solo celle "in avanti": ogni coppia una volta */
            const int x = cx + ox;
            if (x >= ncelle_asse[0]) break;
            for (int oy = (ox == 0 ? 0 : -portata); oy <= portata; ++oy) {
                const int y = cy + oy;
                if (y < 0 || y >= ncelle_asse[1]) continue;
                const int ax = ox > 1 ? ox - 1 : 0, ay = abs(oy) > 1 ? abs(oy) - 1 : 0; /* abs = valore assoluto (intero); x ? a : b = se x allora a, altrimenti b */
                const double resto = raggio2 - (ax * lato) * (ax * lato) - (ay * lato) * (ay * lato);
                if (resto < 0.0) continue;                                  /* colonna sicuramente fuori dal cutoff */
                int oz = (int)(sqrt(resto) / lato) + 1;                     /* sqrt = radice; (int) tronca: celle necessarie lungo z */
                if (oz > portata) oz = portata;
                int z0 = (ox == 0 && oy == 0) ? cz : cz - oz, z1 = cz + oz;
                if (z0 < 0) z0 = 0;
                if (z1 >= ncelle_asse[2]) z1 = ncelle_asse[2] - 1;
                const int base = (x * ncelle_asse[1] + y) * ncelle_asse[2];  /* celle z0..z1 contigue: un solo intervallo */
                unsigned j0 = inizio[base + z0];
                const unsigned j1 = inizio[base + z1 + 1];
                if (ox == 0 && oy == 0) j0 = i + 1;                         /* propria colonna: solo i j dopo i */
                #pragma omp simd reduction(+:fxi, fyi, fzi, ei)
                for (unsigned j = j0; j < j1; ++j) {                        /* ciclo senza if: 4-8 coppie per istruzione */
                    const double dx = xi - xs[j], dy = yi - ys[j], dz = zi - zs[j];
                    const double d2 = dx * dx + dy * dy + dz * dz;          /* distanza al quadrato (Pitagora) */
                    const int dentro = d2 <= raggio2;                       /* un confronto in C vale 1 (vero) o 0 (falso): maschera entro/fuori cutoff */
                    const double r2 = dentro ? d2 : 1.0;                    /* valore innocuo per le coppie lontane */
                    double inv_d = 1.0f / sqrtf((float)r2);                 /* sqrtf = radice in float; (float) converte; 1.0f = costante float: stima veloce di 1/d */
                    inv_d = inv_d * (1.5 - 0.5 * r2 * inv_d * inv_d);       /* un passo di Newton: precisione double */
                    const double inv_d3 = dentro ? inv_d * inv_d * inv_d : 0.0;  /* 1/d^3, oppure 0 se fuori */
                    const double fx = -dx * inv_d3, fy = -dy * inv_d3, fz = -dz * inv_d3;
                    fxi += fx; fyi += fy; fzi += fz;                        /* forza su i */
                    fxs[j] -= fx; fys[j] -= fy; fzs[j] -= fz;               /* stessa forza, opposta, su j (Newton) */
                    ei -= dentro ? inv_d : 0.0;                             /* energia -1/d */
                }
            }
        }
        FX[i] += fxi; FY[i] += fyi; FZ[i] += fzi;                           /* forza su i scritta una volta sola */
        energia += ei;
    }

    /* --- Passo 5: forze riportate all'indice originale (id è una permutazione: nessuna race) --- */
    #pragma omp parallel for schedule(static)
    for (unsigned q = 0; q < n; ++q) {
        forze[originale[q]][0] = FX[q]; forze[originale[q]][1] = FY[q]; forze[originale[q]][2] = FZ[q];
    }
    free(cella_di); free(inizio); free(X); free(Y); free(Z); free(originale); free(cella_ord); free(rango); /* free = restituisce la memoria chiesta con malloc/calloc */
    free(FX); free(FY); free(FZ);
    return energia;
}

/* ======================================================================
 * PERCORSO 2: RETICOLO QUASI PIENO ("pieno meno buchi")
 * ====================================================================== */
#define INDICE3(a, b, c, ny, nz) (((long)(a) * (ny) + (b)) * (nz) + (c))    /* #define = macro, il testo viene sostituito prima di compilare; (long) evita overflow: indice 3D -> 1D */

typedef struct {
    int *sito;                                                              /* sito[3*i + k]: indice intero del corpo i sull'asse k */
    int *occupante;                                                         /* occupante[posto]: indice del corpo nel posto, oppure -1 */
    int *buchi;                                                             /* buchi[3*b + k]: coordinate dei posti vuoti "attesi" */
    long nbuchi;                                                            /* numero di posti vuoti */
    int posti[3];                                                           /* posti della griglia per asse */
    double passo[3];                                                        /* passo della griglia per asse */
    int facce_centrate, parita;                                             /* facce_centrate = 1: tutti i corpi hanno i+j+k con parità = parita */
} reticolo_t;

/* Massimo comun divisore di due lunghezze (algoritmo di Euclide) con tolleranza:
   un resto più piccolo della tolleranza, o così vicino al divisore, vale zero. */
static double mcd(double a, double b, double tolleranza)
{
    if (a < b) { double t = a; a = b; b = t; }                              /* a >= b */
    while (b > tolleranza) {
        double r = fmod(a, b);                                              /* fmod = resto della divisione tra numeri con la virgola */
        if (b - r <= tolleranza) r = 0.0;                                   /* quasi divisibile: resto zero */
        a = b; b = r;
    }
    return a;
}

/* Controlla se i corpi formano un reticolo quasi pieno.
   Restituisce 1 e riempie ret se conviene il percorso 2, altrimenti 0 (si useranno le celle). */
static int rileva_reticolo(unsigned n, double (*pos)[3], double raggio2, reticolo_t *ret,
                           const double minimo[3], const double massimo[3])
{
    ret->sito = ret->occupante = ret->buchi = NULL;                         /* così free() è sempre sicura */

    /* 1. Confini: già calcolati in student_nbody */

    /* 2. Stima del passo da un campione di 64 corpi: MCD delle distanze dal minimo.
          Su dati qualsiasi il MCD diventa minuscolo e si esce subito. */
    const unsigned ncamp = n < 64 ? n : 64;
    for (int k = 0; k < 3; ++k) {
        const double tolleranza = 1e-7 * (massimo[k] - minimo[k] + 1.0);    /* tolleranza per gli arrotondamenti */
        double passo_stimato = 0.0;
        for (unsigned s = 0; s < ncamp; ++s) {
            const double d = pos[(unsigned long)s * n / ncamp][k] - minimo[k]; /* (unsigned long): s * n calcolato su 64 bit, senza overflow; corpi sparsi nel file */
            if (d > tolleranza) passo_stimato = (passo_stimato == 0.0) ? d : mcd(passo_stimato, d, tolleranza);
        }
        if (passo_stimato == 0.0) passo_stimato = 1.0;                      /* asse "piatto" nel campione */
        if ((massimo[k] - minimo[k]) / passo_stimato > 1e6) return 0;       /* passo minuscolo: non è una griglia */
        ret->passo[k] = passo_stimato;
    }

    /* 3-6. Un'unica regione parallela (un solo risveglio dei thread invece di cinque):
          verifica della griglia + parità, dimensioni, mappa posto -> corpo, doppioni. */
    const double raggio = sqrt(raggio2);
    double nposti = 0.0;
    int fuori_griglia = 0, indice_max[3] = {0, 0, 0}, misto = 0, doppi = 0, scarta = 0;
    int posti1 = 0, posti2 = 0;
    {   /* parità del corpo 0, calcolata prima per controllare la parità nello stesso ciclo del passo 3 */
        int somma = 0;
        for (int k = 0; k < 3; ++k) somma += (int)nearbyint((pos[0][k] - minimo[k]) / ret->passo[k]); /* nearbyint = arrotonda all'intero più vicino */
        ret->parita = somma & 1;                                            /* & 1 = ultimo bit: 0 se pari, 1 se dispari */
    }
    ret->sito = malloc(3 * (size_t)n * sizeof *ret->sito);                  /* size_t = tipo intero per le dimensioni di memoria (evita overflow di 3 * n) */
    #pragma omp parallel
    {
        /* 3. Coordinata = minimo + passo * intero; insieme, parità comune (facce centrate) */
        #pragma omp for reduction(|:fuori_griglia, misto) reduction(max:indice_max[:3]) schedule(static)
        for (unsigned i = 0; i < n; ++i) {
            int somma = 0;
            for (int k = 0; k < 3; ++k) {
                const double q = (pos[i][k] - minimo[k]) / ret->passo[k], r = nearbyint(q); /* q = posizione in passi; nearbyint = intero più vicino */
                if (fabs(q - r) > 1e-6) fuori_griglia = 1;                  /* fabs = valore assoluto di un double: corpo fuori griglia */
                ret->sito[3 * i + k] = (int)r;
                if ((int)r > indice_max[k]) indice_max[k] = (int)r;
                somma += (int)r;
            }
            misto |= (somma & 1) != ret->parita;                            /* |= : OR; misto diventa 1 se almeno un corpo ha parità diversa */
        }

        /* 4. Dimensioni ragionevoli: griglia non enorme rispetto ai corpi, tabella piccola */
        #pragma omp single
        {
            for (int k = 0; k < 3; ++k) ret->posti[k] = indice_max[k] + 1;
            nposti = (double)ret->posti[0] * ret->posti[1] * ret->posti[2];
            double nvoci = 1.0;
            for (int k = 0; k < 3; ++k) nvoci *= 2.0 * floor(raggio / ret->passo[k]) + 1.0; /* floor = arrotonda per difetto: voci della tabella per asse */
            posti1 = ret->posti[1]; posti2 = ret->posti[2];
            if (fuori_griglia || nposti > 8.0 * n || nvoci > 2e5) scarta = 1;
            else ret->occupante = malloc((size_t)nposti * sizeof *ret->occupante);
        }                                                                   /* barriera implicita: tutti vedono scarta */

        if (!scarta) {
            /* 6. Mappa posto -> corpo. Scrittura atomica (niente race se due corpi coincidono),
                  poi verifica che ogni corpo abbia "vinto" il proprio posto. */
            #pragma omp for schedule(static)
            for (long p = 0; p < (long)nposti; ++p) ret->occupante[p] = -1; /* tutti i posti vuoti (-1) */
            #pragma omp for schedule(static)
            for (unsigned i = 0; i < n; ++i) {
                const long p = INDICE3(ret->sito[3 * i], ret->sito[3 * i + 1], ret->sito[3 * i + 2], posti1, posti2);
                #pragma omp atomic write
                ret->occupante[p] = (int)i;
            }
            #pragma omp for reduction(|:doppi) schedule(static)
            for (unsigned i = 0; i < n; ++i)
                doppi |= ret->occupante[INDICE3(ret->sito[3 * i], ret->sito[3 * i + 1], ret->sito[3 * i + 2], posti1, posti2)] != (int)i;
        }
    }
    if (scarta || doppi) goto no;                                           /* goto: salta all'etichetta no: (pulizia); non è un reticolo, o due corpi nello stesso posto */
    ret->facce_centrate = !misto;

    /* 7. Lista dei posti vuoti attesi; troppi (oltre n/4) -> non conviene.
          Seriale: è una scansione della griglia, costa una frazione di millisecondo. */
    ret->buchi = malloc((n / 4 + 1) * 3 * sizeof *ret->buchi);
    ret->nbuchi = 0;
    for (int x = 0; x < ret->posti[0]; ++x)
        for (int y = 0; y < posti1; ++y)
            for (int z = 0; z < posti2; ++z) {
                if (ret->facce_centrate && ((x + y + z) & 1) != ret->parita) continue; /* & 1 = pari/dispari: posto di parità "sbagliata", mai pieno */
                if (ret->occupante[INDICE3(x, y, z, posti1, posti2)] >= 0) continue;  /* posto occupato */
                if (ret->nbuchi >= (long)(n / 4)) goto no;                  /* troppi buchi */
                int *nuovo = ret->buchi + 3 * ret->nbuchi++;                /* nbuchi++: usa il valore attuale, poi incrementa; nuovo punta alla terna libera */
                nuovo[0] = x; nuovo[1] = y; nuovo[2] = z;
            }
    return 1;

no:                                                                         /* etichetta di arrivo dei goto: libera la memoria ed esce */
    free(ret->sito); free(ret->occupante); free(ret->buchi);
    return 0;
}

/* Forze ed energia sul reticolo riconosciuto in ret. */
static double nbody_reticolo(unsigned n, const reticolo_t *ret, double raggio2, double (*forze)[3])
{
    const int posti0 = ret->posti[0], posti1 = ret->posti[1], posti2 = ret->posti[2];
    const double raggio = sqrt(raggio2);
    int portata[3], lato_tab[3];                                            /* spostamento massimo e lato tabella */
    for (int k = 0; k < 3; ++k) { portata[k] = (int)floor(raggio / ret->passo[k]); lato_tab[k] = 2 * portata[k] + 1; } /* floor = arrotonda per difetto: spostamento massimo; lato tabella = 2 * portata + 1 */
    const long nvoci = (long)lato_tab[0] * lato_tab[1] * lato_tab[2];

    /* A. Tabella: tab[0..2] = forza (x, y, z) e tab[3] = energia di un corpo spostato di (a,b,c).
          Insieme, la lista degli spostamenti usati (dentro il cutoff, parità giusta).
          Seriale: poche migliaia di voci. */
    double *tab[4];
    for (int c = 0; c < 4; ++c) tab[c] = calloc(nvoci, sizeof(double));     /* voci a zero = nessun contributo */
    int *spost = malloc(nvoci * 4 * sizeof *spost), nspost = 0;             /* malloc: spost[4*o .. 4*o+3] = a, b, c, indice in tabella */
    for (int a = -portata[0]; a <= portata[0]; ++a)
        for (int b = -portata[1]; b <= portata[1]; ++b)
            for (int c = -portata[2]; c <= portata[2]; ++c) {
                if ((a == 0 && b == 0 && c == 0) || (ret->facce_centrate && ((a + b + c) & 1))) continue;
                const double rx = -a * ret->passo[0], ry = -b * ret->passo[1], rz = -c * ret->passo[2];  /* rij = pos[i] - pos[j] */
                const double d2 = rx * rx + ry * ry + rz * rz;
                if (d2 > raggio2) continue;                                 /* fuori dal cutoff */
                const double d = sqrt(d2), inv_d3 = 1.0 / (d * d2);
                const long t = INDICE3(a + portata[0], b + portata[1], c + portata[2], lato_tab[1], lato_tab[2]);
                tab[0][t] = -rx * inv_d3; tab[1][t] = -ry * inv_d3; tab[2][t] = -rz * inv_d3;  /* forza = -rij / d^3 */
                tab[3][t] = -1.0 / d;                                       /* energia della coppia */
                int *o = spost + 4 * nspost++;
                o[0] = a; o[1] = b; o[2] = c; o[3] = (int)t;
            }

    /* B. Somme prefisse 3D: pref[a][b][c] = somma di tab su tutti gli indici < a, < b, < c.
          Servono a sommare tab su un parallelepipedo con 8 letture. Le 4 tabelle in parallelo. */
    const int LP1 = lato_tab[1] + 1, LP2 = lato_tab[2] + 1;
    double *pref[4];
    #pragma omp parallel for schedule(static)
    for (int c = 0; c < 4; ++c) {
        double *s = pref[c] = calloc((long)(lato_tab[0] + 1) * LP1 * LP2, sizeof(double)); /* calloc = memoria azzerata: indice 0 = tutto zero */
        for (int a = 1; a <= lato_tab[0]; ++a)
            for (int b = 1; b < LP1; ++b)
                for (int z = 1; z < LP2; ++z)                               /* inclusione-esclusione */
                    s[INDICE3(a, b, z, LP1, LP2)] = tab[c][INDICE3(a - 1, b - 1, z - 1, lato_tab[1], lato_tab[2])]
                        + s[INDICE3(a - 1, b, z, LP1, LP2)] + s[INDICE3(a, b - 1, z, LP1, LP2)] + s[INDICE3(a, b, z - 1, LP1, LP2)]
                        - s[INDICE3(a - 1, b - 1, z, LP1, LP2)] - s[INDICE3(a - 1, b, z - 1, LP1, LP2)] - s[INDICE3(a, b - 1, z - 1, LP1, LP2)]
                        + s[INDICE3(a - 1, b - 1, z - 1, LP1, LP2)];
    }

    /* C. Reticolo pieno: per ogni corpo, somma di tab sugli spostamenti che restano nel box
          (un parallelepipedo) = 8 letture. Ogni corpo scrive solo la sua forza: nessuna race.
          Energia dimezzata: ogni coppia è vista da entrambi i corpi. */
    double energia = 0.0;
    #pragma omp parallel for reduction(+:energia) schedule(static)
    for (unsigned i = 0; i < n; ++i) {
        int ini[3], fin[3];                                                 /* estremi in indici di tabella (fin escluso) */
        for (int k = 0; k < 3; ++k) {
            const int s = ret->sito[3 * i + k];
            ini[k] = (s < portata[k] ? -s : -portata[k]) + portata[k];      /* spostamento minimo che resta nel box */
            fin[k] = (ret->posti[k] - 1 - s < portata[k] ? ret->posti[k] - 1 - s : portata[k]) + portata[k] + 1;  /* massimo, +1 */
        }
        double somma[4];
        for (int c = 0; c < 4; ++c) {
            const double *s = pref[c];
            somma[c] = s[INDICE3(fin[0], fin[1], fin[2], LP1, LP2)]
                 - s[INDICE3(ini[0], fin[1], fin[2], LP1, LP2)] - s[INDICE3(fin[0], ini[1], fin[2], LP1, LP2)] - s[INDICE3(fin[0], fin[1], ini[2], LP1, LP2)]
                 + s[INDICE3(ini[0], ini[1], fin[2], LP1, LP2)] + s[INDICE3(ini[0], fin[1], ini[2], LP1, LP2)] + s[INDICE3(fin[0], ini[1], ini[2], LP1, LP2)]
                 - s[INDICE3(ini[0], ini[1], ini[2], LP1, LP2)];
        }
        forze[i][0] = somma[0]; forze[i][1] = somma[1]; forze[i][2] = somma[2];
        energia += 0.5 * somma[3];
    }

    /* D. Buchi: ogni posto vuoto toglie il suo contributo ai corpi entro il cutoff.
          In parallelo sui PIANI x dei corpi colpiti (non sui buchi): ogni piano è di
          un solo thread, quindi ogni corpo è scritto da un solo thread. Niente race e
          niente copia privata delle forze (la reduction su forze[:n] costava ~3 ms).
          spost è ordinato per a: per un buco in hx, gli spostamenti che colpiscono il
          piano px hanno a = hx - px e sono contigui, da inizio_a[a] a inizio_a[a+1]. */
    int *inizio_a = malloc((lato_tab[0] + 1) * sizeof *inizio_a);           /* malloc: inizio_a[a] = primo spostamento con quel valore di a */
    for (int a = 0, o = 0; a <= lato_tab[0]; ++a) {
        while (o < nspost && spost[4 * o] + portata[0] < a) ++o;
        inizio_a[a] = o;
    }
    #pragma omp parallel for reduction(+:energia) schedule(dynamic, 1)
    for (int px = 0; px < posti0; ++px) {
        for (long nb = 0; nb < ret->nbuchi; ++nb) {
            const int *buco = ret->buchi + 3 * nb;                          /* il buco */
            const int a = buco[0] - px;
            if (a < -portata[0] || a > portata[0]) continue;                /* buco troppo lontano dal piano */
            for (int o = inizio_a[a + portata[0]]; o < inizio_a[a + portata[0] + 1]; ++o) {
                const int py = buco[1] - spost[4 * o + 1], pz = buco[2] - spost[4 * o + 2];  /* chi lo "vedeva" */
                if (py < 0 || py >= posti1 || pz < 0 || pz >= posti2) continue;  /* fuori dal box */
                const int i = ret->occupante[INDICE3(px, py, pz, posti1, posti2)];
                if (i < 0) continue;                                        /* anche lì un buco */
                const long t = spost[4 * o + 3];
                forze[i][0] -= tab[0][t]; forze[i][1] -= tab[1][t]; forze[i][2] -= tab[2][t];
                energia -= 0.5 * tab[3][t];
            }
        }
    }

    free(inizio_a); free(spost);
    for (int c = 0; c < 4; ++c) { free(tab[c]); free(pref[c]); }
    return energia;
}

/* ======================================================================
 * PUNTO DI INGRESSO: reticolo quasi pieno -> percorso 2, altrimenti percorso 1
 * ====================================================================== */
double student_nbody(unsigned ncorpi, double (*pos)[3], double raggio2, double (*forze)[3])
{
    /* Confini del dominio (minimo e massimo per asse), calcolati una volta sola per i due percorsi.
       È la prima regione parallela: qui libgomp crea i thread. */
    double minimo[3], massimo[3];
    for (int k = 0; k < 3; ++k) minimo[k] = massimo[k] = pos[0][k];         /* si parte dal primo corpo */
    #pragma omp parallel for reduction(min:minimo[:3]) reduction(max:massimo[:3]) schedule(static)
    for (unsigned i = 1; i < ncorpi; ++i)                                   /* ogni thread: min/max della sua parte */
        for (int k = 0; k < 3; ++k) {
            if (pos[i][k] < minimo[k]) minimo[k] = pos[i][k];
            if (pos[i][k] > massimo[k]) massimo[k] = pos[i][k];
        }

    reticolo_t ret;
    if (ncorpi > 1 && rileva_reticolo(ncorpi, pos, raggio2, &ret, minimo, massimo)) {
        const double energia = nbody_reticolo(ncorpi, &ret, raggio2, forze);
        free(ret.sito); free(ret.occupante); free(ret.buchi);
        return energia;
    }
    return nbody_celle(ncorpi, pos, raggio2, forze, minimo, massimo);
}
