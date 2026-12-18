#!/bin/bash
# Regression test for sanitizeJson() in src/util.cu.
#
# sanitizeJson(out, lim, in) must never write more than 'lim' bytes into 'out',
# including the terminating NUL.  The function is static in a CUDA source file,
# so the test extracts it verbatim from src/util.cu and builds it with the host
# compiler; no GPU, CUDA or NCCL is needed.
#
# Usage: tests/test_sanitize_json.sh   (from anywhere; exits non-zero on failure)

set -e
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../src/util.cu"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# Copy the function body: from its definition up to the first closing brace in column 0.
awk '/^static bool sanitizeJson\(/ {p=1} p {print} p && /^}/ {exit}' "$src" > "$tmp/func.inc"
if ! grep -q 'sanitizeJson' "$tmp/func.inc"; then
  echo "could not extract sanitizeJson from $src" >&2
  exit 2
fi

cat > "$tmp/test.cc" <<'EOF'
#include <stdio.h>
#include <string.h>
#include <string>
#include "func.inc"

// Same layout the callers use (char tmp[2048]), followed by a guard byte so that a
// one-byte overrun is caught without relying on sanitizers.
struct Buf {
  char data[2048];
  unsigned char guard;
};

static int failures = 0;

static void check(const std::string &in, const char *what) {
  Buf b;
  memset(b.data, 'X', sizeof(b.data));
  b.guard = 0x5a;
  bool ok = sanitizeJson(b.data, sizeof(b.data), in.c_str());
  bool terminated = memchr(b.data, 0, sizeof(b.data)) != NULL;
  // Expected result: the escaped string is complete iff it fits together with the NUL.
  size_t need = 0;
  for (char ch : in) need += (ch == '"' || ch == '\\' || ch == '/' || ch == '\t' || ch == '\n') ? 2 : 1;
  bool expectOk = need + 1 <= sizeof(b.data);
  if (b.guard != 0x5a) {
    printf("FAIL %s: wrote past the end of the %zu-byte output buffer\n", what, sizeof(b.data));
    failures++;
  } else if (!terminated) {
    printf("FAIL %s: output is not NUL terminated\n", what);
    failures++;
  } else if (ok != expectOk) {
    printf("FAIL %s: returned %d, expected %d\n", what, ok, expectOk);
    failures++;
  }
}

int main() {
  const char escapable[] = {'"', '\\', '/', '\t', '\n'};
  for (char e : escapable) {
    // Put the escapable character at every output offset around the end of the buffer.
    for (int prefix = 2040; prefix <= 2050; prefix++) {
      std::string in(prefix, 'a');
      in += e;
      char what[64];
      snprintf(what, sizeof(what), "prefix %d + escapable 0x%02x", prefix, (unsigned)e);
      check(in, what);
      in += "tail";
      snprintf(what, sizeof(what), "prefix %d + escapable 0x%02x + tail", prefix, (unsigned)e);
      check(in, what);
    }
  }
  // A long path-like string, as found in PATH or LD_LIBRARY_PATH.
  for (int n = 300; n < 2000; n++) {
    std::string in;
    while ((int)in.size() < n) in += "/usr/lib/x";
    in.resize(n);
    check(in, "path-like string");
  }
  if (failures) {
    printf("%d failure(s)\n", failures);
    return 1;
  }
  printf("sanitizeJson: all checks passed\n");
  return 0;
}
EOF

${CXX:-g++} -std=c++11 -Wall -I"$tmp" -o "$tmp/test" "$tmp/test.cc"
"$tmp/test"
