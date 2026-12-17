import json
import re
import unittest

import build


class DemoBuildTests(unittest.TestCase):
    def test_public_build_is_deterministic_and_synthetic(self):
        html = build.render(build.synthetic_payload())
        self.assertEqual(html.encode(), (build.HERE / "index.html").read_bytes())
        extract = lambda key: json.loads(re.search(
            rf'<script id="{key}" type="application/json">(.*?)</script>', html, re.S)[1])
        data = extract("data")
        self.assertEqual(data["mode"], "synthetic")
        self.assertIsNone(extract("policyStudy"))
        self.assertNotIn("checkpoint", data)
        self.assertEqual(len(data["trials"]), 96)
        self.assertEqual(len({(r[0], r[1]) for r in data["trials"]}), 96)
        self.assertTrue(all(re.fullmatch(r"demo-[A-D]", r[0]) for r in data["trials"]))
        confidence = [max(row[3], 1 - row[3]) for row in data["trials"]]
        self.assertLess(min(confidence), .75)
        self.assertGreaterEqual(max(confidence), .75)

    def test_public_build_rejects_real_study(self):
        with self.assertRaises(ValueError):
            build.render(build.synthetic_payload(), {"matched": []})

    def test_private_artifacts_cannot_be_written_in_checkout(self):
        with self.assertRaises(ValueError):
            build.outside_checkout(build.HERE / "private.html")


if __name__ == "__main__":
    unittest.main()
