
# GPT-Lab
# Chapter 1: Understanding Next-Token Prediction

text = "the cat sat on the mat"

# 1. Tokenise at character level for our first experiment
tokens = list(text)

# 2. Build input-target pairs
# Each input character is paired with the next character

for i in range(len(tokens) - 1):
    input_token = tokens[i]
    target_token = tokens[i + 1]

    print(f"Input: {input_token!r} -> Target: {target_token!r}")
