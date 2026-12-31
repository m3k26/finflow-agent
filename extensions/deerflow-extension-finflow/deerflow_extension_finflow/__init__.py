"""FinFlow financial report research tools."""


def __getattr__(name):
    if name == "install":
        from .plugin import install

        return install
    raise AttributeError(name)
