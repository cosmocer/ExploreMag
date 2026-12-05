"""Prepare the Natural Earth layers used by the Windows standalone maps."""

from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent / "build" / "cartopy-data"
FEATURES = ("LAND", "OCEAN", "COASTLINE", "BORDERS", "LAKES", "RIVERS", "STATES")
SCALES = ("110m", "50m", "10m")
SHAPEFILE_SUFFIXES = (".shp", ".shx", ".dbf")


def required_shapefiles():
    from cartopy import feature

    for name in FEATURES:
        layer = getattr(feature, name)
        for scale in SCALES:
            filename = f"ne_{scale}_{layer.name}.shp"
            yield scale, layer.category, layer.name, filename


def verify_map_data(data_dir):
    for _, category, _, filename in required_shapefiles():
        path = data_dir / "shapefiles" / "natural_earth" / category / filename
        for suffix in SHAPEFILE_SUFFIXES:
            component = path.with_suffix(suffix)
            if not component.is_file() or component.stat().st_size == 0:
                raise FileNotFoundError(component)


def prepare():
    from concurrent.futures import ThreadPoolExecutor

    from cartopy import config
    from cartopy.io.shapereader import NEShpDownloader

    config = dict(config, data_dir=DATA_DIR)
    downloader = NEShpDownloader.default_downloader()

    def download(spec):
        scale, category, name, _ = spec
        options = dict(config=config, resolution=scale, category=category, name=name)
        target = downloader.target_path(options)
        if any(
            not component.is_file() or component.stat().st_size == 0
            for component in (target.with_suffix(suffix) for suffix in SHAPEFILE_SUFFIXES)
        ):
            downloader.acquire_resource(target, options)

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(download, required_shapefiles()))
    verify_map_data(DATA_DIR)


if __name__ == "__main__":
    prepare()
