X_dataset = {
    "mmlu": "mmlu",
    "cnn/dailymail": "cnn/dailymail",
    "sharegpt": "Aeala/ShareGPT_Vicuna_unfiltered",
    "alpaca": "tatsu-lab/alpaca",
    "wikitext2": "wikitext2",
}


class LLMEvalRequest:
    def __init__(
        self,
        prompt: str = None,
        answer: str = None,
        prompt_tokens: list[int] = None,
        answer_tokens: list[int] = None,
    ):
        self.prompt = prompt
        self.answer = answer

        self.prompt_tokens = prompt_tokens
        self.answer_tokens = answer_tokens

    def __str__(self):
        if self.answer is None:
            return f"[Prompt ({len(self.prompt_tokens):,})]\n{self.prompt}"

        return f"[Prompt ({len(self.prompt_tokens):,})]\n{self.prompt}\n\n[Answer ({len(self.answer_tokens):,})]\n{self.answer}"

    def __repr__(self):
        return self.__str__()
