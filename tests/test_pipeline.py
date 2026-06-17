import sys
import os
import unittest

# Add src to the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from data_utils import format_sample
from evaluate import parse_response

class TestPipeline(unittest.TestCase):
    def test_format_sample(self):
        sample = {
            "context": {"contexts": ["Context line 1", "Context line 2"]},
            "question": "Does fine-tuning work?",
            "final_decision": "yes",
            "long_answer": "Yes, it adapts the model to domain-specific datasets."
        }
        formatted = format_sample(sample)
        
        # Verify messages keys and content
        self.assertIn("messages", formatted)
        messages = formatted["messages"]
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[2]["role"], "assistant")
        
        # Verify custom values
        self.assertEqual(formatted["final_decision"], "yes")
        self.assertEqual(formatted["long_answer"], "Yes, it adapts the model to domain-specific datasets.")
        self.assertEqual(formatted["question"], "Does fine-tuning work?")
        self.assertEqual(formatted["context_text"], "Context line 1\nContext line 2")

    def test_parse_response(self):
        # Case 1: Standard structured response
        text = "Answer: yes\n\nExplanation:\nThe data shows a clear correlation."
        decision, explanation = parse_response(text)
        self.assertEqual(decision, "yes")
        self.assertEqual(explanation, "The data shows a clear correlation.")
        
        # Case 2: Fallback casing and word-match
        text2 = "Yes, because the study is conclusive."
        decision2, explanation2 = parse_response(text2)
        self.assertEqual(decision2, "yes")
        self.assertEqual(explanation2, "Yes, because the study is conclusive.")

        # Case 3: Match "answer: maybe"
        text3 = "Answer: maybe\nExplanation: Additional research is needed."
        decision3, explanation3 = parse_response(text3)
        self.assertEqual(decision3, "maybe")
        self.assertEqual(explanation3, "Additional research is needed.")

if __name__ == "__main__":
    unittest.main()
