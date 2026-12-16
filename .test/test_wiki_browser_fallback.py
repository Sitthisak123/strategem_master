import unittest
import sys
from pathlib import Path

from src.utils.automation_pipeline import (
    is_mission_strategem_entry,
    make_strategem_display_names_unique,
)
from src.utils.wiki_browser_fallback import extract_strategem_entries_from_html

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from auto_update_manager import get_comparable_remote_entries


class ExtractStrategemEntriesTests(unittest.TestCase):
    def test_parses_current_stratcode_markup(self):
        html = """
        <details>
          <summary>Orbital Strikes</summary>
          <table class="wikitable">
            <tr>
              <td>Orbital Precision Strike</td>
              <td><span class="stratcode">
                <img alt="Stratagem Arrow Right.svg">
                <img alt="Stratagem Arrow Right.svg">
                <img alt="Stratagem Arrow Up.svg">
              </span></td>
            </tr>
          </table>
        </details>
        """

        self.assertEqual(
            extract_strategem_entries_from_html(html),
            [{
                "Index": 1,
                "Category": "Orbital Strikes",
                "Name": "Orbital Precision Strike",
                "Code": "332",
            }],
        )

    def test_parses_legacy_stratagemcodeicon_markup(self):
        html = """
        <details>
          <summary>Support Weapons</summary>
          <table class="wikitable">
            <tr>
              <td>Orbital Precision Strike</td>
              <td><span class="Stratagemcodeicon">
                <img alt="Arrow RIGHT">
                <img alt="Arrow UP">
              </span></td>
            </tr>
          </table>
        </details>
        """

        self.assertEqual(
            extract_strategem_entries_from_html(html),
            [{
                "Index": 1,
                "Category": "Support Weapons",
                "Name": "Orbital Precision Strike",
                "Code": "32",
            }],
        )

    def test_raises_when_no_stratagem_rows_are_found(self):
        with self.assertRaisesRegex(RuntimeError, "no strategem entries"):
            extract_strategem_entries_from_html(
                '<table class="wikitable"><tr><td>Name</td><td>Code</td></tr></table>'
            )

    def test_detects_mission_strategem_names(self):
        self.assertTrue(is_mission_strategem_entry({"Category": "Mission Stratagems", "Name": "Reinforce"}))
        self.assertTrue(is_mission_strategem_entry({"Name": "Call In Super Destroyer"}))
        self.assertFalse(is_mission_strategem_entry({"Category": "Support Weapons", "Name": "LAS-98 Laser Cannon"}))
        self.assertFalse(is_mission_strategem_entry({"Category": "Orbital Strikes", "Name": "Orbital Confetti"}))

    def test_disambiguates_repeated_display_names_without_dropping_codes(self):
        entries = [
            {"Name": "SSSD Delivery", "Code": "4444422"},
            {"Name": "SSSD Delivery", "Code": "44422"},
            {"Name": "Orbital Laser", "Code": "34234"},
        ]

        self.assertEqual(
            make_strategem_display_names_unique(entries),
            [
                {"Name": "SSSD Delivery (4444422)", "Code": "4444422"},
                {"Name": "SSSD Delivery (44422)", "Code": "44422"},
                {"Name": "Orbital Laser", "Code": "34234"},
            ],
        )

    def test_remote_comparison_excludes_mission_strategems(self):
        entries = [
            {"Category": "Mission Stratagems", "Name": "Reinforce", "Code": "24312"},
            {"Category": "Support Weapons", "Name": "LAS-98 Laser Cannon", "Code": "41421"},
            {"Name": "Call In Super Destroyer", "Code": "22441313"},
        ]

        self.assertEqual(
            get_comparable_remote_entries(entries),
            {("LAS-98 Laser Cannon", "41421")},
        )


if __name__ == "__main__":
    unittest.main()
