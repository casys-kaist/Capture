from .utils import X_dataset, LLMEvalRequest
from abc import ABCMeta, abstractmethod
from typing import Optional
import datasets
from transformers import PreTrainedTokenizerBase


def get_dataset_names() -> list[str]:
    return X_dataset.keys()


def load_dataset(name: str, verbose: bool = False):
    if name not in X_dataset:
        print("Invalid a name of datasets. Please use get_dataset_names() or -h")
        return

    match name:
        case "mmlu":
            ds = datasets.load_dataset("cais/mmlu", "all")

        case "wikitext2":
            ds = datasets.load_dataset("wikitext", "wikitext-2-raw-v1")

        case _:
            ds = datasets.load_dataset(X_dataset[name])

    return ds


class Evaluator(metaclass=ABCMeta):
    def __init__(self, dataset_name: str):
        assert (
            dataset_name in X_dataset
        ), "dataset_name(str) should be contained in X_dataset"

        self.ds_name = dataset_name
        self.ds = load_dataset(self.ds_name)
        self.tokenizer: PreTrainedTokenizerBase = None

    def truncate_tokens(self, tokens: list[int], max_token_len: int):
        # Truncate tokens to max_token_len
        if self.tokenizer is None:
            return None

        tokens = tokens[:max_token_len]
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)

        return text, tokens


class EvaluatorFactory:
    @staticmethod
    def create(benchmark: str, num_fewshots: int = 0, seed: int = None):
        match benchmark:
            case "mmlu":
                eval = EvaluatorFactory.create_mmlu(num_shots=num_fewshots, seed=seed)
            case "cnn/dailymail":
                eval = EvaluatorFactory.create_cnn_dailymail(
                    num_fewshots=num_fewshots, seed=seed
                )
            case "sharegpt":
                eval = EvaluatorFactory.create_sharegpt(seed=seed)
            case _:
                raise ValueError(f"Unknown benchmark: {benchmark}")
        return eval

    @staticmethod
    def create_mmlu(tokenizer: PreTrainedTokenizerBase, seed=None):
        from .evals.eval_mmlu import MMLUEvaluator

        return MMLUEvaluator(tokenizer, seed)

    @staticmethod
    def create_cnn_dailymail(num_fewshots: int = 0, seed=None):
        from .evals.eval_cnn_dailymail import CNNDailyMailEvaluator

        return CNNDailyMailEvaluator(num_fewshots, seed)

    @staticmethod
    # ShareGPTEvaluator needs tokenizer (hbkim)
    def create_sharegpt(tokenizer: PreTrainedTokenizerBase, seed=None):
        from .evals.eval_sharegpt import ShareGPTEvaluator

        return ShareGPTEvaluator(tokenizer, seed)

    @staticmethod
    def create_alpaca(tokenizer: PreTrainedTokenizerBase, seed=None):
        from .evals.eval_alpaca import AlpacaEvaluator

        return AlpacaEvaluator(tokenizer, seed)

    @staticmethod
    def create_wikitext2(tokenizer: PreTrainedTokenizerBase, seed=None):
        from .evals.eval_wikitext2 import WikiText2Evaluator

        return WikiText2Evaluator(tokenizer, seed)


if __name__ == "__main__":
    # eval = EvaluatorFactory.create_mmlu(num_fewshots=2)
    eval = EvaluatorFactory.create_cnn_dailymail(num_fewshots=2)
    from pprint import pprint

    res = eval.create_questions(1)
    print(res[0][0])
    print(res[0][1])
    res = eval.grade(res, [res[0][1]])
    print(res)
