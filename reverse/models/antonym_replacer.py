import os
import json
import argparse
from openai import OpenAI

# ============================================================
#                     GLOBAL CONFIGURATION
# ============================================================

GLOBAL_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
GLOBAL_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# Prompt for single replacement (short)
GLOBAL_PROMPT_SINGLE_S = r"""
You are a professional English editor. Follow these rules strictly:

1. Replace ONE phrase (3–6 words).
2. The replacement must:
   - Match word count exactly
   - Contain no words from the original phrase
   - Be contextually correct and grammatically valid
3. Output EXACTLY in this format, no deviations:

=== REPLACEMENT DETAILS ===
Position 1 Replacement:
Original: <original words>
Antonym: <antonym words>

=== MODIFIED FULL TEXT ===
<full modified text>
"""

# Prompt for single replacement (long)
GLOBAL_PROMPT_SINGLE_L = r"""
You are a professional English editor. Follow these rules strictly:

1. Replace ONE phrase (9–12 words).
2. The replacement must:
   - Match word count exactly
   - Contain no words from the original phrase
   - Be contextually correct and grammatically valid
3. Output EXACTLY in this format, no deviations:

=== REPLACEMENT DETAILS ===
Position 1 Replacement:
Original: <original words>
Antonym: <antonym words>

=== MODIFIED FULL TEXT ===
<full modified text>
"""

# Prompt for double replacement
GLOBAL_PROMPT_DOUBLE = r"""
You are a professional English editor. Follow these rules strictly:

1. Replace TWO non-adjacent phrases (3–6 words each).
2. The two phrases must be at least 5 words apart.
3. Each replacement must:
   - Match word count exactly
   - Contain no words from the original phrases
   - Be contextually correct and grammatically valid
4. Output EXACTLY in this format, no deviations:

=== REPLACEMENT DETAILS ===
Position 1 Replacement:
Original: <original words>
Antonym: <antonym words>

Position 2 Replacement:
Original: <original words>
Antonym: <antonym words>

=== MODIFIED FULL TEXT ===
<full modified text>
"""

# ============================================================
#                     CLASS IMPLEMENTATION
# ============================================================

class AntonymReplacer:
    """
    Antonym replacement with hard-protected head/tail regions.
    """

    HEAD_KEEP = 2
    TAIL_KEEP = 2

    def __init__(self):
        if not GLOBAL_API_KEY:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Please export it before running the dataset pipeline."
            )
        self.client = OpenAI(
            api_key=GLOBAL_API_KEY,
            base_url=GLOBAL_BASE_URL
        )

    def load_segments(self, json_path: str):
        """Load WhisperX JSON and join all segments into one text."""
        with open(json_path, "r") as f:
            data = json.load(f)

        segments = data.get("segments", [])
        full_text = " ".join(seg["text"].strip() for seg in segments)
        return full_text, segments

    # ========================================================
    #                 SAFE TEXT SPLITTING
    # ========================================================

    def split_text_safe(self, full_text: str):
        """
        Split text into:
        - head (protected)
        - middle (allowed for replacement)
        - tail (protected)
        """
        words = full_text.split()
        total = len(words)

        if total <= self.HEAD_KEEP + self.TAIL_KEEP + 6:
            return [], full_text, []

        head_words = words[:self.HEAD_KEEP]
        tail_words = words[-self.TAIL_KEEP:]
        middle_words = words[self.HEAD_KEEP : total - self.TAIL_KEEP]

        return head_words, " ".join(middle_words), tail_words

    # ========================================================
    #                 MODEL INTERACTION
    # ========================================================

    def call_model(self, text: str, prompt: str) -> str:
        """Send ONLY middle text to model."""
        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
            stream=False,
        )
        return response.choices[0].message.content

    # ========================================================
    #                 OUTPUT PARSING
    # ========================================================

    def parse_output(self, assistant_output: str):
        """Extract replacement details and modified middle text."""
        lines = [l.strip() for l in assistant_output.split("\n") if l.strip()]

        result = {
            "pos1_original": None,
            "pos1_antonym": None,
            "pos2_original": None,
            "pos2_antonym": None,
            "modified_middle": None,
        }

        for i, line in enumerate(lines):
            if line.startswith("Position 1 Replacement"):
                result["pos1_original"] = lines[i + 1].replace("Original:", "").strip()
                result["pos1_antonym"] = lines[i + 2].replace("Antonym:", "").strip()

            if line.startswith("Position 2 Replacement"):
                result["pos2_original"] = lines[i + 1].replace("Original:", "").strip()
                result["pos2_antonym"] = lines[i + 2].replace("Antonym:", "").strip()

            if line.startswith("=== MODIFIED FULL TEXT ==="):
                result["modified_middle"] = lines[i + 1].strip()

        return result

    # ========================================================
    #                 SAVE FINAL OUTPUT
    # ========================================================

    def save_output(
        self,
        original_json_path: str,
        original_full_text: str,
        head_words,
        parsed: dict,
        tail_words,
        snum
    ):
        """Save final antonym result JSON."""
        save_path = os.path.splitext(original_json_path)[0] + "_antonym.json"

        final_text = (
            (" ".join(head_words) + " ") if head_words else ""
        ) + parsed["modified_middle"] + (
            (" " + " ".join(tail_words)) if tail_words else ""
        )

        output = {
            "original_text": original_full_text,
            "replacement_details": {
                "original_phrase_1": parsed["pos1_original"],
                "antonym_phrase_1": parsed["pos1_antonym"],
                "original_phrase_2": parsed["pos2_original"],
                "antonym_phrase_2": parsed["pos2_antonym"],
            },
            "modified_text": final_text,
            "protected_regions": {
                "head_keep_words": self.HEAD_KEEP,
                "tail_keep_words": self.TAIL_KEEP,
            },
            "snum": snum
        }

        with open(save_path, "w") as f:
            json.dump(output, f, indent=2)

        return save_path

    # ========================================================
    #                 MAIN PIPELINE
    # ========================================================

    def process(self, json_path: str, reptype="1s"):
        print(f"[1] Loading segments from {json_path}...")
        full_text, _ = self.load_segments(json_path)

        head_words, middle_text, tail_words = self.split_text_safe(full_text)

        word_count = len(middle_text.split())

        assert reptype in ["1s", "1l", "2"]
        if reptype == "1s":
            prompt = GLOBAL_PROMPT_SINGLE_S
            snum = 1
        elif reptype == "1l":
            prompt = GLOBAL_PROMPT_SINGLE_L
            snum = 1
        elif reptype == "2":
            prompt = GLOBAL_PROMPT_DOUBLE
            snum = 2

        print(f"[2] Calling model on middle text only (words={word_count})...")
        max_retry = 5

        for attempt in range(1, max_retry + 1):
            print(f"[2] Model attempt {attempt}...")
            output = self.call_model(middle_text, prompt)

            print("[3] Parsing output...")
            parsed = self.parse_output(output)

            missing = (
                not parsed["pos1_original"]
                or not parsed["pos1_antonym"]
                or not parsed["modified_middle"]
            )

            if snum == 2:
                missing = missing or not parsed["pos2_original"] or not parsed["pos2_antonym"]

            if not missing:
                print("[3] ✓ Parsed result complete.")
                break

            if attempt == max_retry:
                print("[3] ✗ Max retries reached. Using last result.")
                break

            print("[3] Incomplete result detected. Retrying...\n")

        print("[4] Saving result JSON...")
        save_path = self.save_output(
            json_path,
            full_text,
            head_words,
            parsed,
            tail_words,
            snum
        )

        print(f"Done. Saved at: {save_path}")
        return snum, parsed


# ============================================================
#                        MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Antonym replacement with protected head/tail regions."
    )
    parser.add_argument("--json", type=str, required=True)

    args = parser.parse_args()

    replacer = AntonymReplacer()
    replacer.process(args.json, reptype="1s")
