import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
from checks.metrics import summary,paired
import microduck

class ReleaseTests(unittest.TestCase):
    def test_pairing_rejects_duplicates(self):
        row=dict(name="x",arm="A")
        with self.assertRaises(ValueError):
            paired([row,row],"AB",1)

    def test_reference(self):
        data=summary()
        self.assertEqual(data["r15"]["D"]["calls"],13)
        self.assertEqual(data["r16"]["S"]["invalid"],0)
        self.assertEqual(data["r17"]["held"],542)

    def test_manifest_tamper(self):
        with TemporaryDirectory() as folder,patch.object(microduck,"BASE",Path(folder)):
            p=Path(folder)/"checks"
            p.mkdir()
            (p/"test.json").write_text('{"data":"bad"}')
            with self.assertRaises(RuntimeError):
                microduck.check_files("test.json")
            (Path(folder)/"data").write_bytes(b"changed")
            with self.assertRaises(RuntimeError):
                microduck.check_files("test.json")

    def test_report_no_services(self):
        with patch("sys.argv",["microduck.py","report"]),patch("webbrowser.open",return_value=True) as browser:
            microduck.main()
            self.assertTrue(browser.call_args.args[0].startswith("file:"))


    def test_portfolio_matches_evidence(self):
        from checks.portfolio import BASE, render
        self.assertEqual(render(), (BASE/"index.html").read_text(encoding="utf8"))
        self.assertIn("19/32", render())
        self.assertIn("10/11", render())

    def test_evidence_files(self):
        microduck.check_files("evidence.json")

