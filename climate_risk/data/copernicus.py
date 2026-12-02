import logging
import os

from collections.abc import Mapping
from pathlib import Path

import cdsapi

_log = logging.getLogger(__name__)

DATA_STORE = "https://cds.climate.copernicus.eu"
FLOOD_DATA_STORE = "https://ewds.climate.copernicus.eu"

# cdsapi reads the key from these, in this order, and its own error names only the file.
SETUP = """No Climate Data Store key was found in CDSAPI_KEY or in {rc_file}.

1. Register or sign in at {key_store}.
2. Copy the personal access token from your profile page.
3. Write it to {rc_file}:

       url: {key_store}/api
       key: <your personal access token>

   and run `chmod 600 {rc_file}`.
4. Accept the dataset's license at {data_store}/datasets/{dataset}?tab=download.

See "Services that need a key" in the getting-started guide's data page."""


def retrieve(
    dataset: str,
    request: Mapping[str, object],
    target: Path,
    *,
    force: bool = False,
    data_store: str = DATA_STORE,
) -> Path:
    """
    Download one request to a Copernicus Climate Data Store dataset unless it is already at ``target``.

    The request queues on the server and can take minutes to hours. The answer goes to a sibling ``.part`` file and
    is moved into place only once complete, so an interrupted download is never mistaken for a cache hit. The client
    reads the API key from ``CDSAPI_KEY`` or ``~/.cdsapirc``, and a missing key raises with the steps to set one up.
    The request always goes to ``DATA_STORE``, whatever url ``CDSAPI_URL`` or ``~/.cdsapirc`` names.

    Parameters
    ----------
    dataset : str
        The dataset's name in the Data Store, as in its URL.
    request : Mapping
        The request as the dataset's download form builds it.
    target : Path
        File to store the answer in. Its directory is created if absent.
    force : bool, optional
        Request again even when ``target`` is already present. Default False.
    data_store : str, optional
        Address of the Copernicus store that serves the dataset. Default ``DATA_STORE``, the Climate Data Store. The
        flood datasets are on ``FLOOD_DATA_STORE`` instead, which takes the same key as the Climate Data Store but
        has its own license pages. A ``CDSAPI_URL`` set in the environment overrides this.

    Returns
    -------
    path : Path
        ``target``, holding the answer.
    """
    if target.exists() and not force:
        return target

    rc_file = Path(os.environ.get("CDSAPI_RC", "~/.cdsapirc")).expanduser()
    if not (os.environ.get("CDSAPI_KEY") or rc_file.exists()):
        raise FileNotFoundError(
            SETUP.format(rc_file=rc_file, key_store=DATA_STORE, data_store=data_store, dataset=dataset)
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    partial.unlink(missing_ok=True)

    _log.info(f"Requesting {target.name} from the Climate Data Store dataset {dataset}")
    cdsapi.Client(url=f"{data_store}/api", quiet=True).retrieve(dataset, dict(request), str(partial))
    os.replace(partial, target)

    return target
