# Editable build settings. Uncomment or add assignments below.
# Standard options: CC, CPPFLAGS, CFLAGS, LDFLAGS, LDLIBS.
# Use += to extend defaults, or = to replace them.
CFLAGS += -O3 -march=native -ffast-math -mprefer-vector-width=512 -fno-math-errno -fno-trapping-math -fvect-cost-model=very-cheap -fsimd-cost-model=unlimited
# CPPFLAGS += -DMY_OPTION=1
# LDFLAGS += -L/path/to/libraries
# LDLIBS += -lmy_library
# Command-line assignments take precedence, e.g. make CFLAGS="-O2 -Wall".
