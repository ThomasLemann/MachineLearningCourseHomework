from collections import Counter
import re

import torch


class SkipGramDataset:
    def __init__(self, corpus, window_size=2, min_count=1):
        self.window_size = int(window_size)
        self.min_count = int(min_count)
        self.tokens = []
        self.vocab = ['word']
        self.word_to_index = {'word': 0}
        self.index_to_word = {0: 'word'}
        self.word_counts = {'word': 1}
        self.pairs = [(0, 0)]

        ## YOUR CODE HERE
        normalized_tokens = [
            tok for tok in self._tokenize(corpus)
            if len(tok) >= 2
        ]
        self.tokens = normalized_tokens

        counts = Counter(self.tokens)
        vocab_items = sorted(
            ((word, cnt) for word, cnt in counts.items() if cnt >= self.min_count),
            key=lambda item: (-item[1], item[0]),
        )

        self.vocab = [word for word, _ in vocab_items]
        self.word_to_index = {word: idx for idx, word in enumerate(self.vocab)}
        self.index_to_word = {idx: word for idx, word in enumerate(self.vocab)}
        self.word_counts = {word: cnt for word, cnt in vocab_items}

        indexed_tokens = [
            self.word_to_index[tok]
            for tok in self.tokens
            if tok in self.word_to_index
        ]
        self.pairs = self._make_pairs(indexed_tokens, self.window_size)

    def _tokenize(self, corpus):
        text = ' '.join(corpus) if isinstance(corpus, (list, tuple)) else str(corpus)
        return [
            self._normalize_token(token)
            for token in re.findall(r'[a-z]+', text, flags=re.IGNORECASE)
        ]

    def _normalize_token(self, token):
        token = token.lower()
        if len(token) > 5 and token.endswith('ing'):
            return token[:-3]
        if len(token) > 4 and token.endswith('ed'):
            return token[:-2]
        if len(token) > 4 and token.endswith('es') and not token.endswith('ses'):
            return token[:-2]
        if len(token) > 3 and token.endswith('s') and not token.endswith('ss'):
            return token[:-1]
        return token

    def _make_pairs(self, indexed_tokens, window_size):
        pairs = []
        for center_position, center_word in enumerate(indexed_tokens):
            left = max(0, center_position - window_size)
            right = min(len(indexed_tokens), center_position + window_size + 1)
            for context_position in range(left, right):
                if context_position != center_position:
                    pairs.append((center_word, indexed_tokens[context_position]))
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        center_word, context_word = self.pairs[index]
        return {
            'center_word': torch.tensor(center_word, dtype=torch.long),
            'context_word': torch.tensor(context_word, dtype=torch.long),
        }
