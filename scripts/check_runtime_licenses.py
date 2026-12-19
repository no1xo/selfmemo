"""Fail-closed license allowlist for installed runtime dependencies."""
from __future__ import annotations

import json
import subprocess
import sys


# Explicitly reviewed permissive licenses. Unknown identifiers fail closed.
ALLOWED = (
    "mit",
    "apache 2.0",
    "apache-2.0",
    "apache software license",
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
        license_name = (package.get("License") or "").strip()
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
