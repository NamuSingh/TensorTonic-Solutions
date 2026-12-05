import numpy as np

def bigram_probabilities(tokens: list) -> dict:
    """
    Returns a dictionary with vocab, counts, and probabilities.
    """
    # Step 1:= create a sorted unique vocab
    vocab = sorted(set(tokens))

    #Step 2:- Find a vocab size
    V = len(vocab)

    # Step3 :- Create a dictionary
    word_index = {word: i for i, word in enumerate(vocab)}
    #Step4:- create an empty counts matrix
    counts = np.zeros((V,V),dtype = int)
    # Step 5: Count consecutive token pairs
    for i in range(len(tokens) - 1):
        current = tokens[i]
        next_token = tokens[i + 1]

        row = word_index[current]
        col = word_index[next_token]

        counts[row, col] += 1

    # Step 6: Apply Add-1 smoothing and calculate probabilities
    probabilities = (counts + 1) / (counts.sum(axis=1, keepdims=True) + V)

    # Step 7: Return the result
    return {
        "vocab": vocab,
        "counts": counts,
        "probabilities": probabilities
    }
