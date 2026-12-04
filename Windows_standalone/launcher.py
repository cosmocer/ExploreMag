"""Entry point for the packaged Windows application."""

import sys

if sys.argv[1:] == ["--self-test"]:
    import ExploreMag
    import gmag
    from gmag import utils

    assert str(gmag.__file__).startswith(str(ExploreMag._RESOURCE_ROOT))
    assert ExploreMag._RESOURCE_ROOT.joinpath(
        "20250712-supermag-stations.txt"
    ).is_file()
    assert not ExploreMag._load_gmag_station_catalogue_compat(utils).empty
    print("ExploreMag packaged dependencies and station catalogues are available")
else:
    from ExploreMag import main

    raise SystemExit(main())
