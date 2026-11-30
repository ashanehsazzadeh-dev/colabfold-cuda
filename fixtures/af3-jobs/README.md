# AlphaFold 3's own job JSONs

Vendored, unmodified, from [google-deepmind/alphafold3][repo] under the Apache
License 2.0. The thirteen named jobs are the worked examples that ship with the
pipeline (its `examples/` directory); `alphafold_input.json` is
`src/alphafold3/common/test_data/`'s kitchen-sink input, which uses nearly every
field the format has at once.

They are inputs you can fold directly, for example:

```
./cf-af3 --job=fixtures/af3-jobs/ubiquitin_monomer.json --out=ub.pdb
./cf-af3 --job=fixtures/af3-jobs/kras_g12c_sotorasib.json --out=kras.pdb
```

All fourteen fold with `cf-af3`. The gates fold some of them as test cases
(`af3/gate.py`: `methylated_dna.json`, `rnaseb_glycosylated.json` and
`alphafold_input.json`; `ef2/gate.py`: `kras_g12c_sotorasib.json`).

[repo]: https://github.com/google-deepmind/alphafold3
