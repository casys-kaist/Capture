"""Terminal color utilities for capture logging."""


class Colors:
    """ANSI color codes for terminal output."""
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    UNDERLINE = "\033[4m"
    RESET = "\033[0m"


def printwc(color: Colors, *args):
    """Print with color - wraps print with color codes."""
    print(color, *args, Colors.RESET)
