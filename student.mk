# Editable build settings. Uncomment or add assignments below.
# Standard options: CC, CPPFLAGS, CFLAGS, LDFLAGS, LDLIBS.
# Use += to extend defaults, or = to replace them.
CFLAGS += -O3 -march=native -ffast-math -fno-math-errno -fno-trapping-math -fvect-cost-model=very-cheap -fsimd-cost-model=unlimited
# CPPFLAGS += -DMY_OPTION=1
# LDFLAGS += -L/path/to/libraries
# fftw3: usata per il percorso rapido su input a reticolo regolare (vedi student.c)
# Command-line assignments take precedence, e.g. make CFLAGS="-O2 -Wall".
