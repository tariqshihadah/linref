# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

**Improvements:**

* Added `DataFrame.lr.distance_to_next()` accessor method (and the underlying `EventsData.distance_to_next()`) for computing the linear distance between each event and its adjacent event within the same group, e.g., the gap between consecutive events along a reference line. Supports configurable measurement anchors (`anchor`, defaulting to the end-to-begin gap for linear events and location-to-location for point events), forward/backward attribution (`direction`), negative-distance handling for overlaps (`negatives={'keep','zero','absolute','raise'}`), and standard-order sorting with realignment to the original event order (`sort`). The accessor returns a `pd.Series` aligned to the DataFrame index.
* Added `linref.__version__` attribute, resolved at import time from the installed package metadata via `importlib.metadata.version()`. Falls back to `"unknown"` when the package metadata cannot be found.
* Added `DataFrame.lr.parallel_project_hausdorff()` accessor method, exposing the existing `linref.ext.spatial.parallel_project_hausdorff()` function through the `.lr` accessor. The active DataFrame serves as the projection target. Also updated documentation example 04 to reflect this simplified pattern.
* Added a `match_on` parameter to `DataFrame.lr.project()` to restrict projections to candidate events whose attributes agree with the input points. Accepts a dict mapping columns in the events collection to columns in the projected DataFrame, mirroring the `events.project(other)` call order (e.g. `{'Route_ID': 'Known_Route_ID'}`), or a string or list of strings when the columns share the same name. Candidates are filtered to attribute matches before the nearest event is selected (for `nearest=True`), and points with no attribute match are preserved as unmatched rows when `dropna=False`.
* Added an optional `match_groups` parameter to `DataFrame.lr.generate_intersections()`, `generate_intersection_pairs()`, and `generate_intersection_nodes()`. When specified, an intersection is only created between two geometries when they share the same value across all named columns, e.g. a road level or layer field (such as OSM `layer`) so that roads on different levels do not create intersection points. The specified columns must not contain null values; a clear `ValueError` is raised otherwise.
* Added `DataFrame.lr.geometry_scale` and `DataFrame.lr.invalid_geometry_scale` properties for spatial linear events. `geometry_scale` reports each event's measure length divided by its geometry length (a valid event has a finite, positive scale), and `invalid_geometry_scale` flags events whose scale is zero (collapsed measure), infinite (zero-length geometry), or undefined. Both return `None` when the LRS is not both linear and spatial. Added the accompanying `GeometryScaleError` and `GeometryScaleWarning` types.
* Added `DataFrame.lr.ignore_chain()` accessor method, a convenience for temporarily disabling chaining (equivalent to `modify_lrs(chain_col=None)`, and also removing the chain column from the LRS key columns if listed there explicitly). The chain column is retained as a regular data column, e.g. `df.lr.ignore_chain().lr.dissolve()`.

**Bug Fixes:**

* Fixed `DataFrame.lr.clip()` to decide membership by geometric overlay against the mask (`intersection` for `keep='inside'`, `difference` for `keep='outside'`) instead of filtering split segments with an exact spatial predicate. Splitting places segment endpoints on the mask boundary, where floating point cannot represent them exactly, so `covered_by` rejected segments which were geometrically inside the mask: `keep='inside'` dropped them and `keep='outside'` returned every segment. 
* `DataFrame.lr.clip()` no longer clips events with complex or closed geometries. A location on such a geometry does not correspond to a single measure, so the measures of their clipped parts cannot be recovered by projection and could previously be wrong. A new `invalid_topology` parameter controls how these events are handled: `'warn'` (default) skips them with a new `GeometryTopologyWarning`, `'ignore'` skips them silently, and `'raise'` raises a `GeometryTopologyError`.
* Fixed `DataFrame.lr.clip()` raising a `KeyError` when called with `cut_geom=False`. It now returns the clipped measures without the geometry and M-enabled geometry columns.
* `DataFrame.lr.clip()` now returns a result which carries the LRS settings of the input DataFrame, so its output can be chained with further `.lr` methods without re-applying the LRS.
* Fixed internal method decorators to preserve wrapped function metadata via `functools.wraps`, so decorated methods now render with proper signatures and docstrings in the API documentation.
* Fixed `LineStringM.cut()` to pin the terminal M values of the cut geometry to the exact requested begin/end measures instead of re-interpolating them. Re-interpolation could introduce sub-ULP drift between adjacent segments' shared borders during the dissolve → resegment workflow, causing `DataFrame.lr.dissolve()` to incorrectly report contiguous geometries as disjointed. Also removed a now-unreachable M/coordinate length-reconciliation branch, since `substring_m_coords()` always returns equal-length arrays.
* `DataFrame.lr.dissolve()` now validates that its key columns (LRS key columns and any `retain` columns) contain no null values, raising a clear `ValueError` naming the offending column(s) instead of failing later with an opaque sort `TypeError`.
* Fixed the `mode` aggregator to return `np.nan` instead of `None` for empty values in its object/string branch, matching the null representation used by the other aggregators (`mean`, `single`, `first`, `last`).
* Improved handling of null-group events in relation operations: events with null group keys are now excluded from grouped relate operations (producing empty rows/columns), null masks are computed robustly for both plain and structured/record key arrays, and mixed-type group keys now raise a clear `TypeError` at the sort boundary.
* `DataFrame.lr.generate_linear_events()` now rejects zero-length geometries up front with a clear `GeometryTopologyError`, and warns with a `GeometryScaleWarning` when the `decimals` rounding parameter collapses one or more events to a zero measure length. Collapsed events previously propagated silently and could cause `DataFrame.lr.dissolve()` to merge geometrically disjoint segments.
* `DataFrame.lr.dissolve()` now warns with a `GeometryScaleWarning` when the input contains zero-length events, which can group non-adjacent segments together and produce unexpected merge results.
* Fixed `DataFrame.attrs` no longer being JSON-serializable once an LRS was set, which caused `DataFrame.to_parquet()` to fail with a `TypeError`. The accessor now stores the LRS as a plain params dict in `attrs` and reconstructs the `LRS` object from it on access.
* Fixed `DataFrame.lr.generate_linear_events()` grouping by an existing chain column when one was already present on a chained DataFrame. Regenerating measures (e.g. with `replace=True`) previously computed chains within each existing chain, collapsing distinct chains to the same index and restarting measures, which produced overlapping events. Events are now always grouped by the base LRS key columns when generating measures and chains.

## 1.0.0 (2026-07-10) - Major Architectural Overhaul

**Breaking Changes:**

* Complete API redesign using pandas accessor pattern
* EventsCollection, EventsGroup, EventsMerge, EventsUnion classes replaced with DataFrame.lr accessor methods
* New LRS (Linear Referencing System) configuration objects for consistent schema definition following geopandas CRS pattern
* EventsData serves as internal computational core instead of user-facing API

**New Features:**

* Direct DataFrame integration through .lr accessor
* Flexible LRS configuration and modification
* Default LRS settings for convenience
* Redesign of M-enabled geometry handling
* Enhanced performance through optimized EventsData implementation
* Simplified, pandas-like method chaining API
* Geometry synchronization control via `geometry_sync` (per-call parameter and `linref.options.default_geometry_sync`) for methods that de-synchronize geometry from event measures (`extend`, `shift`, `round`). Accepted values are `'none'`, `'warn'`, `'error'`, and `'drop'`. The default is `'drop'`, which removes the now-stale geometry column from the result.

**Note:** This is a complete redesign. Users of v0.1.x will need to update their code.

## 0.1.2 (2025-03-18)

* Allow for named index on dataframes being analyzed by `lr.generate_linear_events` by using dynamic indices during spatial join.
* Performance improvements
* Various bug fixes, minor features

## 0.1.1 (2024-08-20)

* Addition of array-like, dataframe label-based, and callable `length` parameter options to the `EventsCollection.to_windows()` method and `distance` parameter to the `EventsCollection.shift()` method. This allows for the creation of segments based on a variable length. This will be made available to other methods in future versions as well.
* Address `numpy>=2.x` compatibility issue in `EventsCollection.dissolve()` method which was causing errors in some cases. More fixes related to `numpy` updates are expected to come in future versions.
* Address datatype loss issues for LRS columns during `EventsCollection.to_windows()` and `EventsUnion.union()` methods. This was causing some instances of key columns to be converted to incorrect dtypes.
* Restructure .targets property to be `keys + [beg, end]` for more intuitive and consistent performance.
* Addition of `min` and `max` aggregation methods to the `EventsMergeAttribute` class.
* Several example Jupyter Notebooks for common use cases have been added to the `examples` folder for user reference. More to come.
* Performance improvements
* Various bug fixes, minor features

## 0.1.0 (2024-01-16)

My heart is in Gaza.

* Initial deployment of synthesis module featuring some tools for generating linear referencing information for chains of linear asset data with geometry but no LRS. These features are currently experimental and outputs should be reviewed for quality and expected outcomes. They will get refined in future versions based on performance in various applications and input from users.
* Addition of `retain` parameter to the `EventsCollection.to_windows()` method which retains all non-target and non-spatial fields from the original events dataframe when performing the operation. Previously, only newly generated target fields would be present in the output `EventsCollection`'s events dataframe.
* Fixed implementation of `EventsCollection.spatials` property to correctly return a list of spatial column labels (e.g., geometry and route column labels) in the events dataframe. This also corrects `EventsCollection.others` which previously incorrectly included these labels.
* Addition of `EventsCollection.clip()` method and expansion of the `EventsCollection.shift()` method for better parameterization.
* Transition to `pyproject.toml` setup with `setuptools`.
* Performance improvements
* Various bug fixes, minor features
* Why not push to v0.1 finally?

## 0.0.10 (2023-05-03)

Not a lot of updates to share, I guess that's a good thing?

* Minor updates to MLSRoute class to account for deprecation of subscripting MultiLineStrings. Most issues were addressed previously but a few were missed, most notably in the MLSRoute.bearing() method and a couple odd cases in the MLSRoute.cut() method.
* Fix minor issue with EventsCollection.project_parallel() implementation related to unmatched sampling points.
* Addition of EventsFrame.cast_gdf() method to cast events dataframes to geopandas geodataframes in-line.
* Performance improvements
* Various bug fixes, minor features

## 0.0.9 (2023-03-02)

First update of 2023. Been a quiet start to the year.

* Add missing .any() aggregation method to EventsMergeAttribute API. Was previously available but missed during a previous update.
* Update documentation
* Performance improvements
* Various bug fixes, minor features

## 0.0.8.post2 (2022-12-23)

Final update of 2022 including small feature updates and bug fixes from 0.0.8. Happy Holidays!

* Add .set_df() method for in-line modification of an EventsFrame's dataframe, inplace or not.
* Addition of suffixes parameter and default setting to EventsUnion.union() method.
* Performance improvements
* Various bug fixes, minor features

## 0.0.8.post1 (2022-12-16)

* Improve performance of .project() method when nearest=False by removing dependence on join_nearby() function and using native gpd features.
* Add .size and .shape properties to EventsFrames and subclasses.
* Various bug fixes, minor features

## 0.0.8 (2022-12-14)

* Improve performance of essential .get_group() method, reducing superfluous initialization of empty dataframes and events collections and improving logging of initialized groups.
* Improve performance of .union() method with updated RangeCollection.union() features and optimized iteration and aggregation of unified data. Performance times are significantly improved, especially for large datasets with many events groups.
* Improve distribute method performance which was added in recent versions.
* Drop duplicates in .project() method when using sjoin_nearest with newer versions of geopandas. Improved validation in .project() method, address edge case where projecting geometry column has a non-standard label (e.g., not 'geometry').
* Added .sort() method to events collection. Default sorting methods remain unchanged.
* Added warnings for missing data in target columns when initializing an EventsFrames through standard methods.
* Remove .project_old() method from events collection due to deprecation.
* Performance improvements
* Various bug fixes, minor features

## 0.0.7 (2022-10-14)

* Refactoring of EventsMerge system from 2D to 3D vectorized relationships for improved performance and accuracy. API and aggregation methods are largely the same.
* Modified closed parameter use in merge relationships in accordance with rangel v0.0.6, which now performs intersections which honor the closed parameter on the left collection as well as the right collection. This provides more accurate results for events which fall on the edges of intersecting events when using left_mod or right_mod closed parameters.
* Updates to account for rangel 0.0.6 version which is now a minimum version requirement. Added other minimum version requirements for related packages.
* Performance improvements
* Various bug fixes, minor features

## 0.0.5.post1 (2022-09-06)

* Address deprecation of length of and iteration over multi-part geometries in shapely
* Remove code redundancies in linref.events.collection for get_most and get_mode

## 0.0.5 (2022-09-01)

* Added sumproduct and count aggregators to EventsMergeAttribute class
* Address deprecation of length of and iteration over multi-part geometries in shapely
* Performance improvements
* Various bug fixes, minor features

## 0.0.4 (2022-06-24)

* Minor feature additions
* Performance improvements
* Addition of logos in github repo
* Various bug fixes, minor features

## 0.0.3 (2022-06-07)

* Various updates for geopandas 0.10+ dependency including improved performance of project methods
* Automatic sorting of events dataframe prior to performing dissolve
* Performance improvements
* Various bug fixes, minor features

## 0.0.2 (2022-04-11)

* Various bug fixes, minor features

## 0.0.1 (2022-03-31)

* Original experimental release.

## Future Improvements

* Check spatial continuity of events groups. This may apply at instantiation of `EventsCollection`.
* Unify direction of opposing routes which converge/diverge at a point (e.g., W Main St and E Main St).
