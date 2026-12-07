def test_lazy_exports_match_all():
    import flowtangent as ft
    import flowtangent.utils as ft_utils

    for pkg in (ft, ft_utils):
        for name in pkg.__all__:
            assert hasattr(pkg, name), f"{pkg.__name__}.__all__ lists {name!r}, which failed to resolve"
