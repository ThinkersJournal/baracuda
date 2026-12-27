kind: feat
---
`baracuda-cuda-vocab` names the whole `cuda:` token set. `TOKEN_SET` lists the 13 tokens the maintainer supports, `cuda:sm61` among them, in canonical order, and a test pins it to the vendored KISS seed's token block. `token_sm_number`, `token_class` and `token_admits` read the sm number, the base-or-exclusive class and the admission relation (`<=` for a base token, `==` for an `a` token) from any such token. The dispatch set (`CATALOG`) and the generated manifest are unchanged and still list four members.
