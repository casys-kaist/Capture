from ..evaluator import Evaluator
from ..utils import LLMEvalRequest
from typing import Optional, Tuple, Generator
import random
from transformers import PreTrainedTokenizerBase, LlamaTokenizer


class ShareGPTEvaluator(Evaluator):
    def __init__(self, tokenizer: PreTrainedTokenizerBase, seed: Optional[int] = None):
        super().__init__("sharegpt")
        self.tokenizer = tokenizer
        self.seed = seed

    # (hbkim) Refactor
    # Merged functionality of sample_rows() into here
    def create_requests(
        self, num_requests: int = 1, num_turns: int = 2, max_token_len: int = 4096
    ) -> Generator[LLMEvalRequest, None, None]:
        """
        Create prompt generator.

        Args:
            num_prompts: number of prompts to get
            num_turns: number of turns per prompt
            max_token_len: maximum number of tokens (prompt + answer)

        Yields:
            (LLMEvalPrompt, prompt token list, answer token list)

        """
        if self.seed is not None:
            random.seed(self.seed)
        else:
            import time

            random.seed(int(time.time()))

        ds = self.ds["train"]
        # NOTE(shlee): To exclude improper conversations, choice an index from a list instead of rand_int()
        data_indices = list(range(len(ds)))

        cnt = 0
        while True:
            chosen_index = random.choice(data_indices)
            sample = ds[chosen_index]

            if len(sample["conversations"]) < num_turns:
                # prevent from being selected again
                data_indices.remove(chosen_index)
                continue

            prompt = ""
            ans = sample["conversations"][num_turns - 1]["value"]
            for turn in range(num_turns - 1):
                prompt += sample["conversations"][turn]["value"]

            prompt_tokens = self.tokenizer(prompt)
            ans_tokens = self.tokenizer(ans)

            data_indices.remove(chosen_index)
            if len(prompt_tokens.input_ids) + len(ans_tokens.input_ids) > max_token_len:
                continue

            yield LLMEvalRequest(
                prompt=prompt,
                answer=ans,
                prompt_tokens=prompt_tokens.input_ids,
                answer_tokens=ans_tokens.input_ids,
            )

            cnt += 1
            if cnt == num_requests:
                break


if __name__ == "__main__":
    model_path = "meta-llama/Llama-2-7b-hf"
    tokenizer = LlamaTokenizer.from_pretrained(model_path)
    eval = ShareGPTEvaluator(tokenizer)
    for req in eval.create_requests(3):
        print("prompt:")
        print(req.prompt)
        print()

        print("answer:")
        print(req.answer)
        print()
        print("-" * 100)
