import pytest


@pytest.mark.slow
def test_lazy_exports_match_all():
    import flowtangent as ft
    import flowtangent.utils as ft_utils

    for pkg in (ft, ft_utils):
        for name in dir(pkg):
            assert hasattr(pkg, name), f"dir({pkg.__name__}) lists {name!r}, which failed to resolve"
