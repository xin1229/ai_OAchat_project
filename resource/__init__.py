"""Project resource package.

This package name shadows Python's Unix-only stdlib ``resource`` module when
the app runs from the repository root. Some third-party libraries, such as
ChromaDB, import ``resource.getrlimit`` during startup. Provide the tiny subset
they need so local imports do not break application boot.
"""

RLIMIT_NOFILE = 8


def getrlimit(resource: int) -> tuple[int, int]:
    if resource != RLIMIT_NOFILE:
        raise ValueError(f"Unsupported resource limit: {resource}")
    return 256, 256
