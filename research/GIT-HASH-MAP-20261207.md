# Git hash map — SHA-1 archive -> SHA-256 lineage (cutover 2026-12-07T22:14Z, PM)

| old (sha1) | new (sha256) | branch/role |
|---|---|---|
| `809df7c` | `96cac458cd3903c6448b46bde4836620ab8de8db41bd684dee0908fca7236a43` | heads/arm/det-gemv |
| `777cf33` | `d5330610db616082a70b47d8444f8b669e482477cd41700c99636a838f71fecf` | heads/main |
| `90adc31` | `8cb94b5d0be5b98aefb3da47bdb162822ff85ad99c3e2f1bdf34eef79c325106` | heads/xc-probe |
| `d2e5ac7` | `03fe1fefe53517470b0c460c5d785d5937e6ea27c41d91d2227c458f6fd28031` | tmp/art |

Full per-commit map (join by author-date + subject): `git log --all --format='%h|%ad|%an|%s' --date=iso-strict` in `$ESV_ROOT.sha1-git.bak` vs this repo yields 1:1 correspondence; trees verified byte-identical (archive sha256 + path/mode set).
