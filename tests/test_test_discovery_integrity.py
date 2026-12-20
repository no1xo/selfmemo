"""Guard against unittest methods hidden below a module main guard."""
from pathlib import Path
import re
import unittest


class TestDiscoveryIntegrityTests(unittest.TestCase):
    def test_test_methods_are_not_nested_under_main_guard(self):
        test_dir = Path(__file__).parent
        for path in sorted(test_dir.glob("test_*.py")):
            lines = path.read_text(encoding="utf-8").splitlines()
            guard = next(
                (
                    index for index, line in enumerate(lines)
                    if re.fullmatch(r"if __name__ == [\"']__main__[\"']:", line.strip())
                ),
                None,
            )
            if guard is None:
                continue
            hidden = [
                f"{path.name}:{index + 1}: {line.strip()}"
                for index, line in enumerate(lines[guard + 1 :], start=guard + 1)
                if re.match(r"^ {4,}def test_", line)
            ]
            self.assertEqual(
                hidden,
                [],
                "unittest test methods after the __main__ guard are not discovered",
            )


if __name__ == "__main__":
    unittest.main()
