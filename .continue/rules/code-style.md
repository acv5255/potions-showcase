---
name: Code Style
---

- Write code in a functional style, where possible
- Avoid directly handling exceptions unless prompted
- Use type hints whenever possible in the style of Python versions > 3.10, meaning you never import `List` from `typing` or similar. Use the built in types when applicable
- When type hinting a `numpy` array, use the import `from numpy.typing import NDArray` to use `NDArray` as the type hint.
