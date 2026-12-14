# QDisc


Notebooks of the paper introducing the library:

> **Discovering quantum phenomena with interpretable machine learning**
> — P. de Schoulepnikoff, H. Poulsen Nautrup, H. J. Briegel and G.
> Muñoz-Gil — Communications Physics (2026),
> [doi:10.1038/s42005-026-02977-x](https://doi.org/10.1038/s42005-026-02977-x)
> — [arXiv:2604.16015](http://arxiv.org/abs/2604.16015)

They reproduce the results of the paper on three quantum systems, each
with a different type of data:

<table>
<colgroup>
<col style="width: 33%" />
<col style="width: 33%" />
<col style="width: 33%" />
</colgroup>
<thead>
<tr>
<th>notebook</th>
<th>system</th>
<th>data</th>
</tr>
</thead>
<tbody>
<tr>
<td><a
href="QDisc_Rydberg.ipynb"><code>QDisc_Rydberg.ipynb</code></a></td>
<td>2D array of Rydberg atoms (13 × 13), experimental data of <a
href="https://www.nature.com/articles/s41586-021-03582-4">Ebadi <em>et
al.</em>, Nature 595, 227 (2021)</a></td>
<td>measurement snapshots</td>
</tr>
<tr>
<td><a
href="QDisc_ClusterIsing.ipynb"><code>QDisc_ClusterIsing.ipynb</code></a></td>
<td>cluster Ising chain (N = 15), exact ground states</td>
<td>classical shadows</td>
</tr>
<tr>
<td><a href="QDisc_FKM.ipynb"><code>QDisc_FKM.ipynb</code></a></td>
<td>Falicov-Kimball model (4 × 4), Monte Carlo</td>
<td>hybrid data: occupations of the localized particles and densities of
the itinerant ones</td>
</tr>
</tbody>
</table>

Each notebook trains the VAE (`qdisc.vae`), analyses its latent
representation and its decoder (conditional probabilities,
reconstruction of observables), and uses symbolic regression
(`qdisc.sr`) to find closed-form expressions for the order parameters of
the identified regimes.

The quantum data are not provided: the cells that load them fail when
run, and the notebooks are meant to be read with their stored outputs.
Trained models and intermediate results are pickled next to the
notebooks (`*.pkl`, not tracked by git).

These notebooks apply the library to research problems. For a
step-by-step introduction to its modules, start with the tutorials on
[VAEs](https://qic-ibk.github.io/qdisc/tutorials/j1j2_tuto1_vae.html)
and [symbolic
regression](https://qic-ibk.github.io/qdisc/tutorials/j1j2_tuto2_sr.html),
which use the J1-J2 model.

# Package versions

For exact reproducibility, the notebooks were run with:

    jax==0.4.38
    jaxlib==0.4.38
    netket==3.15.2
    flax==0.10.4
    optax==0.2.4
    CUDA 12.4

# Citation

``` bibtex
@article{de_schoulepnikoff2026discovering,
  title={Discovering quantum phenomena with interpretable machine learning},
  author={de Schoulepnikoff, Paulin and Poulsen Nautrup, Hendrik and Briegel, Hans J. and Mu{\~n}oz-Gil, Gorka},
  journal={Communications Physics},
  year={2026},
  doi={10.1038/s42005-026-02977-x}
}
```
