"""model_final.py with the part of the single-look spread that is NOT shared as a parameter (idio), instead of the calibrated difference single - shared.

Given the error field (a district's average of its looks' shared parts), the average of a district's looks keeps only the part not shared: so the fixed form of the
look weight, (1/mu + single) / (1/mu + idio), is right (15 Dec: weight 1 over-covers, .92-.93 in sets 25-27). But idio = single - shared from two calibrated, nearly
equal numbers was 0.28 in set 27 against true 0.6, so every look counted about twice too precisely (coverage .82).
Here: idio ~ LogNormal(log(calibrated single - shared), 1); single-look spread 1/kappa = idio + shared x err_size^2; weights computed in the graph from both.
The sampler guide still uses the calibrated numbers (it shapes the path only, never the posterior)."""
import model_final
from model_final import *  # noqa: F403

model_final.IDIO = True
build = model_final.build
