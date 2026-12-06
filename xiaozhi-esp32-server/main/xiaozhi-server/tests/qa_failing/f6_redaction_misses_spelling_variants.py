"""F6: redacted() masks only the exact lower-cased key names in SECRET_KEYS.

A hello or handshake that spells the same secret "api-key", "apiToken", "authToken", "x-auth-token",
"auth_token", "bearer" or "client_secret" is logged in clear at INFO, and the log is served
unauthenticated on the LAN (services/log_web.py). The R1's own hello uses "api_key"/"token", so
today's household is unaffected; this is a hardening gap in the R12 fix (d50e3e2).

Run from the xiaozhi-server dir: python tests/qa_failing/f6_redaction_misses_spelling_variants.py
Exits non-zero while the bug exists.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from core.utils.util import redacted

S = "s3cr3t"
KEYS = ["api-key", "apiToken", "authToken", "auth_token", "x-auth-token", "x-token", "Api-Key",
        "client_secret", "bearer", "access-token", "passwd"]


def main():
    leaked = [k for k in KEYS if S in str(redacted({k: S, "nested": {k: S}}))]
    assert not leaked, f"logged in clear: {leaked}"
    print("ok")


if __name__ == "__main__":
    main()
