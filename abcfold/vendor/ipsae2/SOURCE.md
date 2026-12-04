# ipSAE2 (bundled)

This folder is an unmodified copy of the `ipsae` package from ipSAE2 by the
Dunbrack laboratory, used by ABCFold to calculate ipSAE scores.

- Source: https://github.com/DunbrackLab/IPSAE2
- Version: v0.1.13 (commit 3e959ee), files from `src/ipsae/`
- Licence: MIT, see `LICENSE`

Please cite ipSAE2 and the ipSAE preprint when using these scores:

- Dunbrack, R.L. Rēs ipSAE adhūc loquuntur: What the directionality of
  predicted aligned error in cofolding models can tell us about scoring diverse
  molecular complexes. bioRxiv (2026). doi:10.64898/2026.11.02.763449
- Dunbrack, R.L. Rēs ipSAE loquuntur: What's wrong with AlphaFold's ipTM score
  and how to fix it. bioRxiv (2025). doi:10.1101/2025.02.10.637595

## Updating

Replace the `.py` files and `LICENSE` with those from the new release's
`src/ipsae/` and `LICENSE`, update the version above, and run the ipSAE tests.
Do not edit the bundled files; ABCFold-specific code belongs in
`abcfold/output/ipsae.py`. Once ipSAE2 is published on PyPI, this folder can be
replaced by a dependency.
