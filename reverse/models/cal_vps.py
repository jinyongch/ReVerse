import json
import re
import argparse


def find_phrase_time_range(caption, phrase):    
    clean_phrase = phrase.strip().lower()
    words_list = [word.rstrip(".,!?") for word in clean_phrase.split()]
    
    vowels_list = re.findall(r"[aeiou]+", clean_phrase)
    vowel_sequences_count = len(vowels_list)

    print(words_list)
    if not words_list:
        return None, None, None, None
    
    caption_words = []
    caption_word_infos = []
    
    # Flatten all words
    for segment in caption["segments"]:
        for word_info in segment["words"]:
            caption_words.append(word_info["word"].lower().rstrip(".,!?"))
            caption_word_infos.append(word_info)
    
    # Sliding window search
    for i in range(len(caption_words) - len(words_list) + 1):
        if caption_words[i:i+len(words_list)] == words_list:

            # Sum per-word duration
            duration_sum = sum(
                caption_word_infos[i + j]["end"] - caption_word_infos[i + j]["start"]
                for j in range(len(words_list))
            )

            first_start = caption_word_infos[i]["start"]
            last_end = caption_word_infos[i + len(words_list) - 1]["end"]

            vps = round(vowel_sequences_count / duration_sum, 3)
            duration_sum = round(duration_sum, 3)

            return first_start, last_end, duration_sum, vps
    
    return None, None, None, None


def load_phrase_from_json(json_path, target):
    """
    target: original1 / original2 / antonym1 / antonym2
    """

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    rep = data.get("replacement_details", {})

    mapping = {
        "original1": rep.get("original_phrase_1"),
        "original2": rep.get("original_phrase_2"),
        "antonym1": rep.get("antonym_phrase_1"),
        "antonym2": rep.get("antonym_phrase_2")
    }

    return mapping.get(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find timing for selected phrase type.")
    parser.add_argument("--json", required=True, help="JSON file with original/antonym phrases")
    parser.add_argument("--caption", required=True, help="WhisperX caption JSON")
    parser.add_argument("--target", required=True,
                        choices=["original1", "original2", "antonym1", "antonym2"],
                        help="Which phrase to compute timing for")

    args = parser.parse_args()

    # Load selected phrase
    phrase = load_phrase_from_json(args.json, args.target)
    if not phrase:
        print(f"Phrase '{args.target}' not found in JSON.")
        exit(0)

    print(f"Selected phrase ({args.target}): {phrase}\n")

    # Load caption
    with open(args.caption, "r", encoding="utf-8") as f:
        caption = json.load(f)

    # Compute timing
    start, end, duration, vps = find_phrase_time_range(caption, phrase)

    print("=== Result ===")
    print(f"start: {start}")
    print(f"end: {end}")
    print(f"duration_sum: {duration}")
    print(f"vps: {vps}")
