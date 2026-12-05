# Credits

## Author

PHISE is developed by Vincent Foriel, as part of a PhD thesis on photonic kernel nulling
([VForiel/PhD-Theory](https://github.com/VForiel/PhD-Theory)). To cite it, use the
[citation file](https://github.com/VForiel/PHISE/blob/main/CITATION.cff) of the repository.
PHISE is distributed under the MIT license.

## Use of AI

PHISE was mostly written by hand, by a human. This was a deliberate choice: PHISE was developed during my PhD,
and a PhD is also about learning how to do what one does. Leaving the physics to an AI would have made my own
simulator a black box for me.

AI tools were used for the tasks that are tedious and not critical:

- the documentation, mostly written by AI so that it stays up to date and consistent with the code;
- finding bugs and proposing optimizations.

For version 0.2, AI tools also wrote part of the code: the corrections listed in the changelog, the batch engine and
some of the new modules (`photonics`, `perturbations`, `spectra`, `detection`, `ml`). Every numerical result of
these parts is checked by the validation suite (analytical results, publications, astropy and scipy) and against the
frozen results of version 0.1.1, and every change of a result is recorded in the changelog (see [Design](design.md)).
Since version 0.2, the commits made with an AI are co-signed by it.

That said, I notice that the latest generations of language models can write code that is reliable, fast and
physically consistent. This reflexion is at the origin of [LUMOS](https://lumos.vincent.foriel.pro), an
experimental project: a simulation much more complex and complete than PHISE, whose code is mostly written by AI
this time and still rather clear.
