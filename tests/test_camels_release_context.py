"""CAMELS-US storage choices through the public hydrodatasource resolver."""

import inspect

import hydrodataset
import numpy as np
import pytest
import xarray as xr
import yaml
import zarr
from hydrodataset.camels_us import CamelsUs
from hydrodataset.configs import settings

from hydrodatasource import (
    DatasetResolutionError,
    ResolverContext,
    open_dataset,
    resolve_data_path,
)


def _context(team, root):
    return ResolverContext(
        registry={"camels_us": {"reader": "camels_us", "path": "datasets/us"}},
        storage={
            "default_source": "local",
            "local": {"root": str(root)},
            "s3": {"bucket": "example-data", "prefix": team},
        },
    )


def test_explicit_source_and_relative_path_are_per_context(tmp_path):
    for team in ("a", "b"):
        (tmp_path / team / "datasets" / "us").mkdir(parents=True)
    a = _context("a", tmp_path / "a")
    b = _context("b", tmp_path / "b")
    for ctx, team in ((a, "a"), (b, "b"), (a, "a")):
        assert resolve_data_path("camels_us", source="cloud", ctx=ctx) == (
            f"s3://example-data/{team}/datasets/us"
        )
        assert resolve_data_path("camels_us", ctx=ctx) == str(
            tmp_path / team / "datasets" / "us"
        )


def test_cloud_only_context_cannot_use_home_local_root(tmp_path, monkeypatch):
    home_config = tmp_path / "hydro_setting.yml"
    home_config.write_text(
        yaml.safe_dump({"storage": {"local": {"root": str(tmp_path)}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "DEFAULT_SETTING_PATH", home_config)
    default = ResolverContext(project_root=tmp_path)
    assert resolve_data_path("camels_us", ctx=default) == str(tmp_path)

    storage = {"default_source": "cloud", "s3": {"bucket": "team-data"}}
    cloud = ResolverContext(project_root=tmp_path, storage=storage)
    with pytest.raises(DatasetResolutionError, match="storage.local.root"):
        resolve_data_path("camels_us", source="local", ctx=cloud)
    with pytest.raises(DatasetResolutionError, match="storage.local.root"):
        open_dataset("camels_us", source="local", ctx=cloud, read_only=True)
    assert "local" not in storage
    assert resolve_data_path("camels_us", ctx=default) == str(tmp_path)


HAS_RELEASE = "release" in inspect.signature(CamelsUs).parameters


@pytest.mark.skipif(HAS_RELEASE, reason="Only for legacy CAMELS-US readers")
def test_legacy_reader_fails_instead_of_ignoring_release(tmp_path):
    with pytest.raises(TypeError, match="release"):
        open_dataset(
            "camels_us",
            ctx=_context("a", tmp_path),
            source="cloud",
            release="rel-A",
            read_only=True,
        )


@pytest.fixture
def release_store(tmp_path, monkeypatch):
    """Route only the specified S3 stores to real, read-only synthetic Zarr."""
    if not HAS_RELEASE:
        pytest.skip("Requires a release-aware hydrodataset CAMELS-US reader")

    stores = {}
    for team, release, area, flow in (("a", "rel-A", 100, 3), ("b", "rel-B", 220, 7)):
        root = f"s3://example-data/{team}/datasets/us/zarr/camels_us/releases/{release}"
        basin = ["01013500"]
        attrs = xr.Dataset(
            {"area_km2": ("basin", [area], {"units": "km^2"})},
            coords={"basin": basin},
        )
        ts = xr.Dataset(
            {"q_cms_obs": (("basin", "time"), [[0, flow]], {"units": "m^3/s"})},
            coords={
                "basin": basin,
                "time": np.array(["2000-01-01", "2000-01-02"], dtype="datetime64[ns]"),
            },
        )
        for name, data in (("attributes", attrs), ("timeseries", ts)):
            path = tmp_path / team / f"{name}.zarr"
            data.to_zarr(path, consolidated=True, zarr_format=2)
            stores[f"{root}/{name}.zarr"] = path

    def from_url(url, *, storage_options, read_only):
        assert read_only
        assert storage_options["endpoint_url"] == "https://example.invalid"
        if "/releases/missing/" in url:
            raise FileNotFoundError(url)
        if "/releases/denied/" in url:
            raise PermissionError("access denied")
        assert url in stores, f"Unapproved store: {url}"
        return zarr.storage.LocalStore(stores[url], read_only=True)

    def forbid_other_access(*args, **kwargs):
        pytest.fail("Unexpected access outside the two release stores")

    monkeypatch.setattr(settings, "DEFAULT_SETTING_PATH", tmp_path / "absent.yml")
    monkeypatch.setattr(zarr.storage.FsspecStore, "from_url", staticmethod(from_url))
    monkeypatch.setattr("s3fs.S3FileSystem", forbid_other_access)
    return {
        "read_only": True,
        "storage_options": {"endpoint_url": "https://example.invalid"},
        "cache_path": tmp_path,
    }


def _sample(ds):
    ids = ds.read_object_ids().tolist()
    with ds.read_attr_xrdataset(ids, ["area"]) as attrs:
        area = attrs.area.load().item(), attrs.area.attrs["units"]
    with ds.read_ts_xrdataset(ids, ["2000-01-02", "2000-01-02"], ["streamflow"]) as ts:
        flow = ts.streamflow.load().item(), ts.streamflow.attrs["units"]
    return ds.release_id, ids, area, flow


def test_release_matches_direct_reader_across_contexts(tmp_path, release_store):
    a, b = _context("a", tmp_path), _context("b", tmp_path)
    for team, ctx, release, area, flow in (
        ("a", a, "rel-A", 100, 3),
        ("b", b, "rel-B", 220, 7),
        ("a", a, "rel-A", 100, 3),
    ):
        ds = open_dataset(
            "camels_us", ctx=ctx, source="cloud", release=release, **release_store
        )
        direct = hydrodataset.open_dataset(
            "camels_us",
            source="cloud",
            uri=f"s3://example-data/{team}/datasets/us",
            release=release,
            **release_store,
        )
        expected = release, ["01013500"], (area, "km^2"), (flow, "m^3/s")
        assert _sample(ds) == _sample(direct) == expected
        with pytest.raises(PermissionError):
            ds.cache_attributes_to_zarr()


@pytest.mark.parametrize("release", ["missing", "denied"])
def test_unavailable_release_does_not_fall_back(tmp_path, release_store, release):
    from hydrodataset.configs.release import ReleaseNotReadyError
    from hydrodataset.exceptions import DatasetPermissionError

    ds = open_dataset(
        "camels_us",
        source="cloud",
        ctx=_context("a", tmp_path),
        release=release,
        **release_store,
    )
    error = ReleaseNotReadyError if release == "missing" else DatasetPermissionError
    with pytest.raises(error):
        ds.read_object_ids()
