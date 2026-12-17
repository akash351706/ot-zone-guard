#!/usr/bin/env bash
# Builds the simulator library from the public C source. usage: build_tep.sh TENNESSEE_EASTMAN_CHALLENGE_DIR
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"; t="$1/TEMEX"; w="$(mktemp -d)"
python3 -I - "$t/temexd.c" "$w/core.inc" "$t/teprob.h" "$w/teprob.h" <<'P'
import sys, re
h = open(sys.argv[3], encoding='latin-1').read(); i = h.index('// Prototypes'); open(sys.argv[4], 'w').write(h[:i] + h[h.index('double pow_dd', i):])  # its prototypes clash with the static functions
s = open(sys.argv[1], encoding='latin-1').read(); a = s.index('static struct {'); b = s.index('/*====', a); c = s.index('// SUBROUTINE TEFUNC'); e = s.index('#ifdef  MATLAB_MEX_FILE    /* Is this'); body = s[c:e]
protos = [re.sub(r'\s+', ' ', m[1]) + ';' for m in re.finditer(r'^(?:/\*[^\n]*?\*/\s*)?(static (?:int|doublereal) \w+\([^;{]*?\))\s*\{', body, re.M)]
open(sys.argv[2], 'w').write(s[a:b] + '\n'.join(protos) + '\ndouble d_mod(doublereal *, doublereal *);\ndouble pow_dd(doublereal *, const doublereal *);\n' + body)
P
gcc -O3 -march=native -ffp-contract=off -fPIC -shared -w -I"$w" -o "$here/src/tep/libtep.so" "$here/src/tep/wrap.c" -lm && echo built
