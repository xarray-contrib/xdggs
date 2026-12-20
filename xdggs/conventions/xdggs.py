import copy
import warnings
from collections.abc import Hashable
from typing import Any

import xarray as xr

from xdggs.conventions.base import Convention
from xdggs.conventions.errors import DecoderError
from xdggs.conventions.utils import infer_grid_name
from xdggs.grid import DGGSInfo
from xdggs.utils import GRID_REGISTRY


class Xdggs(Convention):
    def decode(
        self,
        ds: xr.Dataset,
        *,
        grid_info: dict[str, Any] | DGGSInfo | None = None,
        name: Hashable | None = None,
        index_options: dict[str, Any] | None = None,
    ) -> xr.Dataset:
        if name is None:
            name = "cell_ids"

        try:
            var = ds[name]
        except KeyError:
            raise DecoderError(
                f"xdggs convention: Cannot find the cell ids coordinate ({name})"
            )

        if len(var.dims) != 1:
            # TODO: allow 0D
            raise DecoderError(
                "xdggs convention: cell id coordinate must be 1D"
                f" but has dims {tuple(var.dims)}"
            )
        [dim] = var.dims

        try:
            grid_name = var.attrs["grid_name"]
        except KeyError:
            raise DecoderError(
                "xdggs convention: no grid name found (`grid_name`)."
                " Try choosing a different convention or verify the dataset metadata."
            ) from None

        if grid_name not in GRID_REGISTRY:
            raise DecoderError(f"xdggs convention: unknown grid name: {grid_name}")
        index_cls = GRID_REGISTRY[grid_name]

        info_cls = getattr(index_cls, "_info_cls", None)
        if info_cls is None:
            warnings.warn(
                DeprecationWarning(
                    f"The index implementation for grid {name!r} does not declare its info class."
                    " This will be required in the future."
                )
            )
            # infer info class
            import inspect

            module = inspect.getmodule(index_cls)
            info_cls_candidates = [
                obj
                for name, obj in inspect.getmembers(module)
                if name.endswith("Info") and name != "DGGSInfo"
            ]
            if len(info_cls_candidates) != 1:
                raise DecoderError(
                    f"xdggs convention: failed to infer the grid info class for grid {name!r}."
                    " Please ask the implementing library to declare it explicitly."
                )
            info_cls = info_cls_candidates[0]

        if grid_info is None:
            try:
                grid_info = info_cls.from_dict(copy.deepcopy(var.attrs))
            except TypeError as e:
                raise DecoderError(
                    "xdggs convention: failed to interpret the variable metadata"
                ) from e
        elif not isinstance(grid_info, DGGSInfo):
            raise DecoderError(
                f"xdggs convention: invalid type for `grid_info`: {type(grid_info)}"
            )

        index = index_cls(
            var.data, name=name, dim=dim, grid_info=grid_info, **index_options
        )

        return ds.assign_coords(xr.Coordinates.from_xindex(index))

    def encode(self, ds: xr.Dataset, *, encoding: None = None) -> xr.Dataset:
        coord = ds.dggs._name

        grid_name = infer_grid_name(ds.dggs.index)
        metadata = {"grid_name": grid_name} | ds.dggs.grid_info.to_dict()

        # TODO: `assign_coords` + `assign_attrs` drops the index
        ds_ = ds.copy(deep=False)
        ds_[coord].attrs.update(metadata)
        return ds_.drop_indexes(coord)
