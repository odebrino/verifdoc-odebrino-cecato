# Corpus sources

The course kit supplied `data/corpus/uncertainties.jsonl`, an extract of the public signatures and docstrings of `uncertainties` 3.2.3 made on 2 December 2026. Its initial inventory contains 84 entries. The upstream project is [uncertainties](https://github.com/lmfit/uncertainties). The [BSD three-clause license](uncertainties-LICENSE.txt) is copied from the installed distribution.

## Curated corpus

The curated corpus retains the 84 distinct entry IDs and signatures from the kit and adds eight API entries. The documentation records the following checks on version 3.2.3.

| Entry | Check |
| --- | --- |
| `uncertainties.ufloat` | Omitting `std_dev` or passing `None` raises `TypeError`. |
| `uncertainties.ufloat_fromstr` | Both scientific-notation examples have nominal value `385000.0` and standard deviation `23000.0`. |
| `uncertainties.unumpy.uarray` | Omitting `std_devs`, passing `None`, or supplying only the old pair of sequences raises `TypeError`. |
| `uncertainties.unumpy.std_devs` | Plain numeric elements produce zero standard deviation. |

The shared-calibration passages for `covariance_matrix` and `correlated_values` are original project material under the repository's MIT license. They use the scenario in the project plan. Running `python data/examples/shared_calibration.py` reproduces the example from the pinned library.

The entries for `uncertainties.umath.atan2` and `uncertainties.umath.degrees` are original project documentation under the repository's MIT license. They describe the positional call forms and scalar uncertainty propagation checked against the installed 3.2.3 release.

The entries for `uncertainties.unumpy.ulinalg.pinv`, `uncertainties.unumpy.ulinalg.inv`, `uncertainties.umath.sqrt`, `uncertainties.umath.radians`, `uncertainties.umath.exp`, and `uncertainties.umath.expm1` document behavior checked with uncertainties 3.2.3 and NumPy 2.5.5. These entries are original project material under the MIT license.

| Corpus | Entries | Words | Qwen3 tokens | SmolLM2 tokens |
| --- | ---: | ---: | ---: | ---: |
| Course extract | 84 | 6,366 | 10,208 | 11,113 |
| Curated corpus | 92 | 6,754 | 10,802 | 11,731 |

Counts cover the `doc` field. Words are whitespace-delimited. Each entry is encoded separately without special tokens using Qwen/Qwen3-1.7B at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` and HuggingFaceTB/SmolLM2-360M-Instruct at `a10cc1512eabd3dde888204e902eca88bddb4951`.

## Language-model evaluation material

The Python examples in `ppl/python_examples.py` and the English prose in `ppl/english_prose.txt` are original course-project materials covered by the repository's MIT license. The evaluation script scores them separately from the extracted upstream docstrings. The structured-format dataset also uses licensed course-project and upstream API documentation. The build script keeps training and test symbols disjoint and preserves the original API license notice in this repository.

`ppl/french_prose.txt` contains chapters I through VI of Book One of Victor Hugo's public-domain novel *Les Misérables*, Volume I, *Fantine* (1862). The transcription is from [Project Gutenberg ebook 17489](https://www.gutenberg.org/ebooks/17489), produced by www.ebooksgratuits.com and Chuck Greif. The excerpt preserves the chapter headings and transcription, with normalized line endings and without the ebook front matter. The French prose and the authored English prose are separate samples.
