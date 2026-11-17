#include "student.h"
#include <math.h>
#include <stdlib.h>
#include <omp.h>

/*
 * Griglia di celle (cell list) con celle di lato pari al cutoff.
 * Due corpi entro il cutoff stanno per forza nella stessa cella o in celle adiacenti,
 * quindi ogni corpo deve guardare solo 27 celle (la sua + le 26 attorno).
 */
double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    const double side = sqrt(cut2); /* lato della cella = cutoff */

    /* trovo massimo e minimo dello spazio in cui sto lavorando*/
    double lo[3], hi[3];
    for (int k = 0; k < 3; ++k) lo[k] = hi[k] = pos[0][k];
    for (unsigned i = 1; i < nbodies; ++i)
        for (int k = 0; k < 3; ++k) {
            if (pos[i][k] < lo[k]) lo[k] = pos[i][k];
            if (pos[i][k] > hi[k]) hi[k] = pos[i][k];
        }

    /* Numero di celle per asse */
    int nc[3];
    for (int k = 0; k < 3; ++k) nc[k] = (int)((hi[k] - lo[k]) / side) + 1;
    //a questo punto ho "quantizzato" lo spazio cartesiamo in celle
    const int ncells = nc[0] * nc[1] * nc[2]; // e il totale delle celle è questo

    //a questo punto, quanti corpi mi aspetto in ogni cella
    int *cell_of = malloc(nbodies * sizeof *cell_of);
    int *start   = calloc(ncells + 1, sizeof *start);   /* start[c]..start[c+1]-1 = corpi della cella c */
    for (unsigned i = 0; i < nbodies; ++i) {
        int cx = (int)((pos[i][0] - lo[0]) / side);
        int cy = (int)((pos[i][1] - lo[1]) / side);
        int cz = (int)((pos[i][2] - lo[2]) / side);
        cell_of[i] = (cx * nc[1] + cy) * nc[2] + cz;
        start[cell_of[i] + 1]++;
    }
    for (int c = 0; c < ncells; ++c) start[c + 1] += start[c];   /* conteggi -> posizioni di inizio */

    //riordino l'array in modo da avere gli elementi nella stessa cella contigui
    double (*p)[3] = malloc(nbodies * sizeof *p); // posizioni riordinate
    unsigned *id = malloc(nbodies * sizeof *id); // indice originale
    int *cell_s = malloc(nbodies * sizeof *cell_s);// cella, in ordine riordinato
    int *next = malloc(ncells * sizeof *next); //puntatore di servizio
    for (int c = 0; c < ncells; ++c) next[c] = start[c];
    for (unsigned i = 0; i < nbodies; ++i) {
        int q = next[cell_of[i]]++;
        p[q][0] = pos[i][0]; p[q][1] = pos[i][1]; p[q][2] = pos[i][2];
        id[q] = i;
        cell_s[q] = cell_of[i];
    }

    //calcolo tutte le forze
    double (*fs)[3] = calloc(nbodies, sizeof *fs); //qui ci sarà il risultato riordinato
    double ene = 0.0;

    #pragma omp parallel for reduction(+:ene) reduction(+:fs[:nbodies][:3]) schedule(dynamic, 64)
    for (unsigned i = 0; i < nbodies; ++i) {
        const int c  = cell_s[i];
        const int cz = c % nc[2];
        const int cy = (c / nc[2]) % nc[1];
        const int cx = c / (nc[1] * nc[2]);
        const double xi = p[i][0], yi = p[i][1], zi = p[i][2];
        double fxi = 0.0, fyi = 0.0, fzi = 0.0, ei = 0.0;

        for (int ox = -1; ox <= 1; ++ox) {
            const int x = cx + ox;
            if (x < 0 || x >= nc[0]) continue;
            for (int oy = -1; oy <= 1; ++oy) {
                const int y = cy + oy;
                if (y < 0 || y >= nc[1]) continue;
                for (int oz = -1; oz <= 1; ++oz) {
                    const int z = cz + oz;
                    if (z < 0 || z >= nc[2]) continue;
                    const int nb = (x * nc[1] + y) * nc[2] + z;

                    /* Ogni coppia una volta sola:
                       - celle con indice minore: le gestirà l'altro corpo;
                       - stessa cella: solo i j dopo i;
                       - celle con indice maggiore: tutti i corpi. */
                    if (nb < c) continue;
                    unsigned j0 = (nb == c) ? i + 1 : (unsigned)start[nb];
                    unsigned j1 = (unsigned)start[nb + 1];

                    for (unsigned j = j0; j < j1; ++j) {
                        const double dx = xi - p[j][0];
                        const double dy = yi - p[j][1];
                        const double dz = zi - p[j][2];
                        const double d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 <= cut2) {
                            const double d = sqrt(d2), inv = 1.0 / (d * d2);
                            const double fx = -dx * inv, fy = -dy * inv, fz = -dz * inv;
                            fxi += fx; fyi += fy; fzi += fz;
                            fs[j][0] -= fx; fs[j][1] -= fy; fs[j][2] -= fz;
                            ei -= 1.0 / d;
                        }
                    }
                }
            }
        }
        fs[i][0] += fxi; fs[i][1] += fyi; fs[i][2] += fzi;
        ene += ei;
    }

    //riporto le celle nel loro ordine iniziale
    for (unsigned q = 0; q < nbodies; ++q) {
        forces[id[q]][0] = fs[q][0];
        forces[id[q]][1] = fs[q][1];
        forces[id[q]][2] = fs[q][2];
    }

    free(cell_of); free(start); free(p); free(id); free(cell_s); free(next); free(fs);
    return ene;
}