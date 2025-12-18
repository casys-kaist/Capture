"""Singleton base class for capture components."""
import pickle


class BaseSingleTon:
    """Base singleton class that ensures only one instance exists.

    Child classes must implement the init() method.
    """

    def __new__(cls, *args, **kwargs):
        if not hasattr(cls, "_instance"):
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        cls = type(self)
        if not hasattr(cls, "_init"):
            cls._init = True
            self.init()  # Must be implemented in child class

    def serialize(self) -> bytes:
        """Serialize instance state to bytes."""
        return pickle.dumps(self.__dict__)

    def deserialize(self, state_dict: bytes):
        """Restore instance state from bytes."""
        self.__dict__.update(pickle.loads(state_dict))
