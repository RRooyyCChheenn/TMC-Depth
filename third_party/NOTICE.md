# Third-party notice

The top-level `GPL-3.0-only` license covers the project's original contributions.
It does not replace the licenses, copyright notices, or attribution requirements
of the third-party material listed below.

## Video-Depth-Anything

Parts of `src/models/video_depth_anything/` are adapted from Video-Depth-Anything, upstream commit `4f5ae23172ba60fd7bc11ef671cca678842c7072`.

The local research version modifies the temporal head and streaming model integration. The upstream Apache-2.0 license is preserved at `licenses/Video-Depth-Anything-LICENSE`.

## DINOv2 and Depth Anything V2

The backbone implementations under `src/models/*/dinov2*` and `src/models/depth_anything_v2/` are based on Depth Anything V2, upstream commit `e5a2732d3ea2cddc081d7bfd708fc0bf09f812f1`, and retain their upstream copyright headers. The upstream Apache-2.0 license is preserved at `licenses/Depth-Anything-V2-LICENSE`.

## tianmoucv

Tianmou decoding is used as an external dependency. The tested local source revision is `069aaf952debf84a95cb37aec8331ba6aba7f1b8`, version `0.4.2.1`, distributed under GPL-3.0. It is not vendored into this repository.
