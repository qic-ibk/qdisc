# Third-party code in the VAE4QDynamics project

## `O2_analysis/vV_recur.py`

Copied without modification (apart from removing three demo lines at the end) from
`examples/vV_recur.py` of [VanVleckRecursion.jl](https://github.com/oameye/VanVleckRecursion.jl),
distributed under the MIT License. The original Python implementation is by Xu Xiao
([vanVleck-recursion](https://github.com/xiaoxuisaac/vanVleck-recursion)); it implements the recursion of
Venkatraman, Xiao, Cortiñas, Eickbusch and Devoret, Phys. Rev. Lett. 129, 100601 (2022).

License of VanVleckRecursion.jl (`LICENSE` of that repository):

```
MIT License

Copyright (c) 2025 Xu Xiao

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

## `qdisc/dynamics/core.py` (total-correlation estimator)

The minibatch-stratified-sampling estimator of the total correlation is adapted from
[disentangling-vae](https://github.com/YannDubs/disentangling-vae) (MIT License).
