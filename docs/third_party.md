# Attribution and third-party notices

## EnzymeTuning

The files in `data/ecgem/` originate from [hongzhonglu/EnzymeTuning](https://github.com/hongzhonglu/EnzymeTuning). The bundled query/condition tables are derived in part from these inputs. `code/conditional_gan.py` adapts the published EnzymeTuning conditional GAN architecture to PyTorch and the ecGEM-RL feedback interface.

The following upstream copyright and permission notice is retained for these materials:

```text
MIT License

Copyright (c) 2023 Hongzhong Lu @Shanghai Jiao Tong University

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Molecular data and pretrained representations

- [DLKcat](https://github.com/SysBioChalmers/DLKcat) supplies the external kinetic measurements and substrate annotations used in query preparation.
- [UniProt](https://www.uniprot.org/) supplies the external *Saccharomyces cerevisiae* sequence export used for gene-to-sequence mapping.
- [ESM](https://github.com/facebookresearch/esm) supplies the pretrained protein encoder downloaded during feature extraction.
- [RDKit](https://github.com/rdkit/rdkit) supplies molecular parsing and Morgan fingerprints.
- [MMseqs2](https://github.com/soedinglab/MMseqs2) supplies protein sequence clustering.

External measurement exports and pretrained weights are obtained separately; their upstream terms continue to apply. Derived protein/substrate identifiers and annotations in the bundled mappings retain their attribution to these resources.

## Optimization software

[COBRApy](https://github.com/opencobra/cobrapy) and [optlang](https://github.com/opencobra/optlang) provide the metabolic optimization interface. Gurobi is a separately installed solver and requires a valid license. No Gurobi license or proprietary solver binary is distributed in this repository.
