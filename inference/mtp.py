"""Qwen3.6 MTP: shifted draft prefill and target-verified token blocks."""

import numpy as np


class DraftModel:
    def __init__(self, load, embedding):
        self.embedding = embedding
        self.prefill = load("prefill_mtp.hmm")
        self.decode = load("decoder_mtp.hmm")
        for name in ("past_key_cache", "past_value_cache"):
            self.decode.set_dev_input(name, self.prefill.get_dev_input(name))

    def _run(self, module, tokens, hidden, start):
        shape = module.get_input_info("next_token_embedding").shape
        embeddings = np.zeros(shape, dtype=np.float16)
        states = np.zeros(shape, dtype=np.float16)
        embeddings[0, : len(tokens)] = self.embedding[tokens]
        states[:, : len(tokens)] = hidden
        module.set_input("next_token_embedding", embeddings)
        module.set_input("post_norm_hidden", states)
        module.set_input("past_seq_length", np.array([start], dtype=np.int32))
        module.set_input(
            "current_input_length", np.array([len(tokens)], dtype=np.int32)
        )
        module.run(sync=True)

    def prime(self, tokens, hidden, start, previous):
        # Draft input pairs target hidden[i] with the embedding of token i+1.
        anchor = hidden[:, len(tokens) - 1 : len(tokens)].copy()
        states = hidden[:, : len(tokens) - 1]
        if start:
            states = np.concatenate([previous, states], axis=1)
        else:
            tokens = tokens[1:]
        if tokens:
            self._run(self.prefill, tokens, states, max(0, start - 1))
        return anchor

    def advance(self, token, hidden, position):
        self._run(self.decode, [token], hidden, position)

    def propose(self, token, hidden, start, count):
        proposals = []
        for offset in range(count):
            self._run(self.decode, [token], hidden, start - 1 + offset)
            logits = self.decode.get_output("logits").numpy()
            token = int(logits.astype(np.float32).argmax())
            proposals.append(token)
            hidden = self.decode.get_output("post_norm_out").numpy()
        return proposals
