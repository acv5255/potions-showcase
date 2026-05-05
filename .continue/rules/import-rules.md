---
name: Import rules
---

- When generating Pythion code that requires imports, never, ever remove any of the imports that already exist. Check the imports to ensure that the _only_ things that you are doing are _adding_ imports if they are necessary. You may neither remove nor modify the existing imports, only add to what is already there.
