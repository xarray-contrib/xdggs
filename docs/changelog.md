# Changelog

## 0.7.1 (_unreleased_)

- Support extracting additional coordinates from `DataArray` objects in `explore` ({pull}`289`)
- Support alignment and integer or list `isel` for the healpix MOC index ({pull}`291`)

## 0.7.0 (2026-09-29)

:::{note}
The dependency on `anywidget=0.11` results in conflicts with `lonboard<0.17.0` due to an upper-bound on `anywidget` in `lonboard` when installing from PyPI (conda-forge is fine). To work around this, additionally install `lonboard>=0.17.0b0`.
:::

- Do not mutate the input dataset when decoding ({pull}`226`)
- Properly decode ellipsoids for the CF convention ({pull}`228`)
- Rewrite the map widgets using `anywidget` ({pull}`248`)
- Resolve ellipsoid names on user input ({pull}`257`)
- Support the ellipsoids for the healpix MOC index ({pull}`258`)
- Lazy coordinates for the healpix MOC index ({pull}`259`)
- Support serializing indexes to zarr with compressed coordinates ({pull}`262`
- Use `H3HexagonLayer` to visualize H3 data ({pull}`263`)
- Support missing coordinates for the zarr convention and fail on missing required properties ({pull}`260`)
- Infer a suitable convention if none given ({pull}`269`)
- Wrap all returned indexes in a `DGGSIndex` instance ({pull}`270`)

## 0.6.0 (2026-02-05)

- Support variable-sized cells with the `"zuniq"` indexing scheme in `healpix` ({pull}`207`)
- Fix alignment of healpix datasets ({pull}`208`)
- Refactor the keyword arguments to `DGGSIndex.sel`, allowing `RangeMOCIndex.sel` to succeed ({pull}`211`)
- Support converting between different conventions ({pull}`179`)

## 0.5.0 (2025-12-12)

- Support ellipsoids for `healpix` ({pull}`194`)
- Move the plotting code into a custom `anywidget`-based widget ({pull}`199`)
- Temporarily remove the interactive facet plot feature ({pull}`200`)

## 0.4.0 (2025-11-03)

- support interactive facet plots and combining maps ({pull}`183`)

## 0.3.0 (2025-09-26)

### New features

- support for alignment between indexes with the same grid parameters ({pull}`166`)
- allow choosing a moc-based index for healpix ({pull}`153`)

## 0.2.2 (2025-09-15)

### New features

- Compute parent and child cell ids ({pull}`62`)

### Bug fixes

- make sure arrays passed to `arro3` are C contiguous ({pull}`168`)

## Internals

- migrate to `pixi` and `hatchling` ({pull}`167`)

## 0.2.1 (2025-08-05)

### New features

- officially support python 3.13 ({pull}`162`)

### Breaking changes

- drop support for python 3.10 ({pull}`162`)

### Documentation

- Documentation Contributor's Guide + Github Button ({pull}`137`)

## 0.2.0 (2025-02-12)

## New features

- allow adding additional coords to the cell inspection table in the map ({pull}`122`)
- allow passing `matplotlib` colormap objects to `explore` ({pull}`120`)
- support plotting multi-dimensional data ({pull}`124`)
- allow overriding the grid info data using the function or a new accessor ({pull}`63`, {pull}`121`)

## Bug fixes

- use explicit `arrow` API to extract cell coordinates ({issue}`113`, {pull}`114`)
- correct the `HealpixIndex` `repr` ({pull}`119`)

## Internal changes

- add initial set of tests for `explore` ({pull}`127`)
- adapt to recent changes on RTD ({pull}`122`)

## 0.1.1 (2024-11-25)

### Bug fixes

- properly reference the readme in the package metadata ({pull}`106`)

## 0.1.0 (2024-11-25)

### Enhancements

- derive cell boundaries ({pull}`30`)
- add grid objects ({pull}`39`, {pull}`57`)
- decoder function ({pull}`47`, {pull}`48`)
- rename the primary grid parameter to `level` ({pull}`65`)
- interactive plotting with `lonboard` ({pull}`67`)
- expose example datasets through `xdggs.tutorial` ({pull}`84`)
- add a preliminary logo ({pull}`101`, {pull}`103`)

### Bug fixes

- fix the cell centers computation ({pull}`61`)
- work around blocked HTTP requests from RTD to github ({pull}`93`)

### Documentation

- create a readme ({pull}`70`)
- create the documentation ({pull}`79`, {pull}`80`, {pull}`81`, {pull}`89`)
- fix headings in tutorials ({pull}`90`)
- rewrite the readme ({pull}`97`)

### Internal changes

- replace `h3` with `h3ronpy` ({pull}`28`)
- setup CI ({pull}`31`)
- tests for the healpix index ({pull}`36`)
- testing utils for exception groups ({pull}`55`)

## 0.0.1 (2023-11-28)

Preliminary version of `xdggs` python package.
