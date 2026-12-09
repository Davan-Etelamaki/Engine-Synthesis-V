# manifest — r2-sm87 build evidence (generated at commit time; excludes this file)

- toolchain: /usr/local/cuda-13.4/bin/nvcc V13.4.46 (cuda_13.4.r13.4/compiler.38501229_0); cuobjdump same install
- tool sha256: e853cc2c5b9921f0e288ccd498e847e1e06d429db09aff4d2ac8e9c4e8265968  /usr/local/cuda-13.4/bin/nvcc
- tool sha256: f10d8990e3de994ee787d2a1b1aa02c205bffc179b9e156890a8e5c224074661  /usr/local/cuda-13.4/bin/cuobjdump
- source base: git 3a5356e + single-hunk Makefile edit (build-cuda-all -> "sm_87 sm_89 sm_120"); kernels/** unmodified
- artifact: bin/libes_kernels.so sha256 b6e866252ffa76f169481372971f7d61457840beb14a134ad74c7b616d4d201b
- pre-rebuild backup kept off-repo: /tmp/r2-sm87/prev/libes_kernels.so 55923f7dc02d787ff6d059c124b22cf1dc7403693dcff6480b1cbb6c43fe514b (already sm_87-bearing, see cc87-notes)
- repro: `make build-cuda-all` then `/usr/local/cuda-13.4/bin/cuobjdump [-res-usage] bin/libes_kernels.so`

## contents
450ece35b14998a65e588a56ac0018523dafc89f7f75a17ff5395b1be7c064de  build.log
d7f8b5f9be8bc5eca0d931845fa349b695e22100bf8782c8c078870280f463d7  res-usage-raw.txt
96d91e39b678864ee8f985c99e468be6cd69cb217f986a3aabac93e16bfbf8ab  res-usage.tsv
dab98e5bfdb7724ca7f73b7517575aaad72432b32513420e010f1bbb0c63bfa7  res-usage-delta-sm87-vs-sm89.txt
c845018a180dd2152da8f9e03ad8df441954ea57bca282e8cde0b5b75761bd34  cc87-notes.md
