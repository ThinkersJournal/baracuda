kind: feat
---
A multi-output elementwise op whose input is read through a view (`Permute`, `Layout` or `Nested`) now lowers on the strided schedule. Every output is stored from the viewed read. Device tests cover a transposed read and a strided-slice read, each with two outputs.
