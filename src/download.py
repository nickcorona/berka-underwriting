"""Fetch the Berka (PKDD'99) files and verify checksums. Skips files already present and valid.

Source: public GitHub mirror of the original PKDD'99 Discovery Challenge files (the original
host lisp.vse.cz no longer serves them). Row counts match the published dataset description.
"""
import hashlib
import urllib.request
from common import RAW

MIRROR = "https://raw.githubusercontent.com/caionormando/berka-financial-data-set/master/"
SHA256 = {
    "account.asc": "215f4bfcb2520ab8d41154f22b5b294050cc142bb0c7362b05ab6da4742432eb",
    "card.asc": "a4531f8d48f21ed54ba994701547170eac156260fe5c781ec8e2063e1976ba25",
    "client.asc": "2b2f5253f21418c4e1366051a988d5e184dd18d3f2159d28dd9fd086819c15e9",
    "disp.asc": "77e08c0988473998abe8b1802446c7c1c1eccb76841c34295baa9b9fdc98d4cc",
    "district.asc": "d5422aa7326fde860b7285adee5e454d914f70900b66c6411528b2b8893ba0ce",
    "loan.asc": "0cf9fbe7ec2ebb7a2547243d9af5f63f8c064e8f9982917cc000292bcee1fa1e",
    "order.asc": "c1d909d5d8a56ce679646c3f56544053ecec4d9688e995758e7a58532e811d00",
    "trans.asc": "111c70dc6626411d1d6547245c318b507e0c2892093f092d579468b71619bd3e",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


RAW.mkdir(parents=True, exist_ok=True)
for name, digest in SHA256.items():
    path = RAW / name
    if path.exists() and sha(path) == digest:
        continue
    print(f"downloading {name}")
    urllib.request.urlretrieve(MIRROR + name, path)
    if sha(path) != digest:
        raise SystemExit(f"checksum mismatch for {name}")
print("raw data present and verified")
