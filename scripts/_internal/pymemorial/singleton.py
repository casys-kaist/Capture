"""Singleton base class."""
import pickle


class BaseSingleTon:
    """Base singleton class that ensures only one instance exists."""

    def __new__(cls, *args, **kwargs):
        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        cls = type(self)
        if not hasattr(cls, "_init"):
            cls._init = True
            self.init()

    def serialize(self) -> bytes:
        return pickle.dumps(self.__dict__)

    def deserialize(self, state_dict: bytes):
        self.__dict__.update(pickle.loads(state_dict))
