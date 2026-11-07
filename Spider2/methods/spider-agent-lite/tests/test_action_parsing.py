"""CreateFile parsing: the history shows actions via str(action), and that text must
parse back to the same action. Also accepts the old ''' form the model learned to copy."""
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from spider_agent.agent.action import CreateFile  # noqa: E402

TQ = "'" * 3  # ''' without confusing editors / string literals


class TestCreateFileParsing(unittest.TestCase):
    def test_history_format_round_trips(self):
        a = CreateFile(code='import json\nprint("hi")', filepath="/workspace/x.py")
        b = CreateFile.parse_action_from_text("Thought: t\n\nAction: " + str(a))
        self.assertIsNotNone(b)
        self.assertEqual((b.filepath, b.code), (a.filepath, a.code))
        self.assertIn("```", str(a))  # documented format, not the old ''' one

    def test_old_triple_quote_form_from_log(self):
        text = (
            "Thought: Let me check.\n\nAction: CreateFile(filepath='/workspace/explore2.py':\n"
            + TQ + "\nimport json\n\nfor t in ['a', 'b']:\n    print(f\"{t}: ok\")\n" + TQ + ")"
        )
        b = CreateFile.parse_action_from_text(text)
        self.assertIsNotNone(b)
        self.assertEqual(b.filepath, "/workspace/explore2.py")
        self.assertTrue(b.code.startswith("import json"))
        self.assertTrue(b.code.rstrip().endswith('print(f"{t}: ok")'))

    def test_old_form_keeps_inner_docstrings(self):
        text = (
            'Action: CreateFile(filepath="/workspace/y.py"):\n' + TQ + "\n"
            "def f():\n    " + TQ + "doc" + TQ + "\n    return 1\n" + TQ + ")"
        )
        b = CreateFile.parse_action_from_text(text)
        self.assertIsNotNone(b)
        self.assertIn(TQ + "doc" + TQ, b.code)
        self.assertTrue(b.code.rstrip().endswith("return 1"))

    def test_documented_form_still_preferred(self):
        b = CreateFile.parse_action_from_text('Action: CreateFile(filepath="z.py"):\n```\nprint(1)\n```')
        self.assertEqual((b.filepath, b.code), ("z.py", "print(1)"))

    def test_real_failures_from_bq074_log_now_parse(self):
        log = os.path.join(os.path.dirname(__file__), "..", "logs", "agemem_training_20261031_045053.log")
        if not os.path.exists(log):
            self.skipTest("bq074 log not present")
        lines = open(log, encoding="utf-8", errors="replace").read().split("\n")
        idx = [i for i, l in enumerate(lines) if "Failed to parse action from response, try again" in l]
        total = parsed = 0
        for i in idx:
            j = i - 1
            while j > 0 and "- spider_agent - INFO - Response:" not in lines[j]:
                j -= 1
            resp = "\n".join(lines[j:i])
            if "Action: CreateFile" not in resp:
                continue
            total += 1
            parsed += CreateFile.parse_action_from_text(resp) is not None
        self.assertGreater(total, 0)
        self.assertEqual(parsed, total, f"{total - parsed} of {total} CreateFile failures still unparsed")


if __name__ == "__main__":
    unittest.main()
