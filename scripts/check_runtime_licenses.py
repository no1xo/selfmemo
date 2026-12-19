"""Fail-closed license allowlist for installed runtime dependencies."""
from __future__ import annotations

import json
import subprocess
import sys


# Explicitly reviewed permissive licenses. Unknown identifiers fail closed.
# Some build tools are present in the CI interpreter but are not runtime deps.
BUILD_TOOLS = {"setuptools"}

# This wheel omits license metadata; its upstream repository contains an MIT
# LICENSE file. Pin the reviewed exception to the exact inspected release.
VERIFIED_OVERRIDES = {"py_rust_stemmers": ("0.1.8", "MIT (verified upstream LICENSE)")}

ALLOWED = (
    "mit",
    "apache 2.0",
    "apache-2.0",
    "apache software license",
    "apache license, version 2.0",
    "bsd-2-clause",
    "bsd-3-clause",
    "bsd 2-clause",
    "bsd 3-clause",
    "2-clause bsd",
    "3-clause bsd",
    "isc",
    "python software foundation",
    "psf",
    "unlicense",
    "zlib",
    "mozilla public license 2.0",
    "historical permission notice and disclaimer",
    "hpnd",
    "cc0 1.0",
)


def main() -> int:
    result = subprocess.run(
        ["pip-licenses", "--format=json"],
        check=True,
        capture_output=True,
        text=True,
    )
    packages = json.loads(result.stdout)
    rejected = []
    for package in packages:
        name = package.get("Name", "<unknown>")
        version = package.get("Version", "<unknown>")
        if name.lower() in BUILD_TOOLS:
            print(f"BUILD TOOL (excluded from runtime audit): {name}=={version}")
            continue

        license_name = (package.get("License") or "").strip()
        override = VERIFIED_OVERRIDES.get(name.lower())
        if override is not None:
            expected_version, verified_license = override
            if version != expected_version:
                rejected.append((name, version, f"unreviewed version; reviewed {expected_version}"))
                continue
            license_name = verified_license

        normalized = license_name.lower()
        if not any(allowed in normalized for allowed in ALLOWED):
            rejected.append((name, version, license_name or "<missing>"))

    for package in packages:
        print(f"{package.get('Name')}=={package.get('Version')}: {package.get('License')}")
    if rejected:
        print("\nLICENSE POLICY FAILURE: unreviewed or missing licenses:", file=sys.stderr)
        for name, version, license_name in rejected:
            print(f"  {name}=={version}: {license_name}", file=sys.stderr)
        return 1
    print(f"LICENSE POLICY PASS: {len(packages)} packages use reviewed permissive licenses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
