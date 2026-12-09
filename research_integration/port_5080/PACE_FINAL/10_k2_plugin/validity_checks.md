# PART 10 validity checks

G-parity (K2G on our F logits, Textures seed 1, vs 01_main M2 per domain): max |dH| 0.00e+00 -> PASS

| method | adapted params (code) | head start == source | head unchanged (all streams) | G-lin frac < 1e-4 | G-lin max rel | native score = -entropy(logits) | native recompute max diff |
|---|---|---|---|---|---|---|---|
| ostta | LayerNorm affine only: imagenet/method/ostta.py:157-172 (requires_grad False for all, True for LayerNorm) | True | True | 1.0 | 1.5603459242340287e-07 | True | 2.006415389388394e-08 |
| eataunient | LayerNorm affine only: imagenet/method/eata_unient.py:316-331 | True | True | 1.0 | 1.5668286718516711e-07 | True | 4.012830778776788e-08 |
| stamp | LayerNorm (stamp.py configure_model); output = mean softmax over views, stamp.py:186-217 |  | n/a (not run) |  |  |  |  |
| doco | prompt tokens only: imagenet/method/doco.py:382-394 (all params frozen, model.prompts trainable) | True | True | 1.0 | 1.4847448295946724e-07 | True | 2.4453187585926628e-08 |

Valid methods (G-head and G-lin): ['ostta', 'eataunient', 'doco']
