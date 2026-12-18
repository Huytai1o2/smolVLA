"""Export the two AgriVLA Rule Chains through the tenant's read API."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = "https://app.coreiot.io"
CHAINS = {
    "AI_Server": "fd10e430-ece3-11f1-8cb1-23c5ff51d6f6",
    "Yolo_Uno": "cebed420-ece3-11f1-8cb1-23c5ff51d6f6",
}


def get(path: str, authorization: str) -> tuple[bytes, dict]:
    request = Request(BASE + path, headers={"Accept": "application/json"})
    request.add_unredirected_header("X-Authorization", authorization)
    try:
        with urlopen(request, timeout=20) as response:
            payload = response.read()
    except HTTPError as error:
        raise SystemExit(f"CoreIoT GET {path}: HTTP {error.code}") from None
    except URLError as error:
        raise SystemExit(f"CoreIoT GET {path}: {error.reason}") from None
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError(f"CoreIoT GET {path}: JSON object expected")
    return payload, data


def backup(authorization: str, output: Path):
    exports = {}
    for name, chain_id in CHAINS.items():
        path = f"/api/ruleChain/{chain_id}"
        raw_chain, chain = get(path, authorization)
        raw_metadata, metadata = get(f"{path}/metadata", authorization)
        if (chain.get("id", {}).get("id") != chain_id or chain.get("name") != name
                or metadata.get("ruleChainId", {}).get("id") != chain_id
                or not isinstance(metadata.get("nodes"), list)):
            raise ValueError(f"Unexpected Rule Chain response for {name}")
        exports[f"{name}.json"] = raw_chain
        exports[f"{name}.metadata.json"] = raw_metadata

    output.mkdir(mode=0o700)
    for filename, raw in exports.items():
        with (output / filename).open("xb") as stream:
            stream.write(raw)
        (output / filename).chmod(0o600)
    with (output / "SHA256SUMS").open("x") as stream:
        for filename, raw in exports.items():
            stream.write(f"{hashlib.sha256(raw).hexdigest()}  {filename}\n")
    print(f"Backed up {len(CHAINS)} Rule Chains at {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth-file", required=True, type=Path,
                        help="Local file containing one 'Bearer …' or 'ApiKey …' header value.")
    parser.add_argument("--output", required=True, type=Path, help="New directory for the snapshots.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh backup directory.")
    authorization = args.auth_file.read_text().strip()
    scheme, _, value = authorization.partition(" ")
    if scheme not in {"Bearer", "ApiKey"} or not value or any(c.isspace() for c in value):
        parser.error("The auth file must contain one Bearer or ApiKey credential.")
    backup(authorization, args.output)


if __name__ == "__main__":
    main()
